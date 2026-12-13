//! Splitting CPU work across a persistent pool of worker threads. Used by
//! the CPU matvecs, dequantization and fp16 conversion for GPU upload.
//!
//! The pool matters: starting and joining 16 threads costs about 2 ms on
//! Windows, and a token of a large MoE model makes hundreds of parallel
//! calls. So does how idle workers wait. Workers that sleep between calls
//! are woken through the OS, which on Windows added 0.15–0.35 ms to every
//! call while Qwen3-Coder-Next decoded (the GPU calls between layers leave
//! the CPU idle just long enough for them to fall asleep). Here they spin
//! for [`SPIN`] after each call before sleeping, as llama.cpp's thread pool
//! does, and the calling thread works on the job too.

use std::cell::{Cell, UnsafeCell};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::*};
use std::sync::{Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

/// Below this much work (roughly multiply-adds or element operations),
/// starting threads costs more than it saves.
pub const PAR_MIN_WORK: usize = 1 << 18;

/// How long an idle worker spins, waiting for the next job, before it
/// sleeps.
const SPIN: Duration = Duration::from_millis(2);

/// Number of threads that work on a job, the caller included: the
/// available cores, capped at 16 because the work is memory-bound well
/// before that. Set SSD_LLM_THREADS to override (1 disables threading).
pub fn cpu_threads() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("SSD_LLM_THREADS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&n| n > 0)
            .unwrap_or_else(|| {
                std::thread::available_parallelism()
                    .map(|n| n.get())
                    .unwrap_or(1)
                    .min(16)
            })
    })
}

/// Chunks per worker thread: more, smaller chunks let fast cores take over
/// work from slow ones (hybrid CPUs have both).
const CHUNKS_PER_THREAD: usize = 4;

/// The job state, one word so a chunk is claimed with one compare-and-swap:
/// job number (`EPOCH_BITS`), chunk count and next chunk (`IDX_BITS` each).
/// A worker that read an older job's state fails the swap, so it can never
/// run a chunk of a job other than the one it claimed it from.
const IDX_BITS: u32 = 20;
const MAX_CHUNKS: usize = (1 << IDX_BITS) - 1;
const IDX_MASK: u64 = (1 << IDX_BITS) - 1;

fn unpack(v: u64) -> (u64, usize, usize) {
    (
        v >> (2 * IDX_BITS),
        ((v >> IDX_BITS) & IDX_MASK) as usize,
        (v & IDX_MASK) as usize,
    )
}

type Task = dyn Fn(usize) + Sync;

struct Pool {
    state: AtomicU64,
    /// The current job's function. Written only by the dispatcher, before
    /// it publishes the job, and read only by threads that claimed a chunk
    /// of it: the job can't finish, and so can't be replaced, before they
    /// are done.
    task: UnsafeCell<Option<*const Task>>,
    done: AtomicUsize,
    panicked: AtomicUsize,
    /// One job at a time; a second caller runs its job itself.
    dispatch: Mutex<()>,
    sleeping: AtomicUsize,
    sleep: Mutex<()>,
    wake: Condvar,
}

// SAFETY: `task` is only written while no other thread can read it (see its
// comment); everything else is atomic or locked.
unsafe impl Sync for Pool {}
unsafe impl Send for Pool {}

thread_local! {
    /// Set on pool workers and while a thread dispatches: a parallel call
    /// from inside a job runs on the calling thread instead of waiting for
    /// workers that are busy with the outer job.
    static IN_POOL: Cell<bool> = const { Cell::new(false) };
}

impl Pool {
    fn get() -> &'static Pool {
        static POOL: OnceLock<&'static Pool> = OnceLock::new();
        POOL.get_or_init(|| {
            let pool: &'static Pool = Box::leak(Box::new(Pool {
                state: AtomicU64::new(0),
                task: UnsafeCell::new(None),
                done: AtomicUsize::new(0),
                panicked: AtomicUsize::new(0),
                dispatch: Mutex::new(()),
                sleeping: AtomicUsize::new(0),
                sleep: Mutex::new(()),
                wake: Condvar::new(),
            }));
            for i in 1..cpu_threads() {
                std::thread::Builder::new()
                    .name(format!("ssd-llm-worker-{i}"))
                    .spawn(move || pool.worker())
                    .expect("failed to start a worker thread");
            }
            pool
        })
    }

    fn has_work(&self) -> bool {
        let (_, n, idx) = unpack(self.state.load(SeqCst));
        idx < n
    }

    /// Claim and run chunks of the current job until none are left.
    fn work(&self) {
        loop {
            let v = self.state.load(Acquire);
            let (_, n, idx) = unpack(v);
            if idx >= n {
                return;
            }
            if self
                .state
                .compare_exchange_weak(v, v + 1, AcqRel, Acquire)
                .is_err()
            {
                continue;
            }
            // SAFETY: chunk `idx` of the job published with `v` is ours, so
            // that job is still running and `task` is still its function.
            let task = unsafe { (*self.task.get()).expect("published job") };
            let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                // SAFETY: the dispatcher keeps the function alive until
                // every chunk is done.
                unsafe { (*task)(idx) }
            }));
            if ran.is_err() {
                self.panicked.fetch_add(1, Relaxed);
            }
            self.done.fetch_add(1, Release);
        }
    }

    fn worker(&self) {
        IN_POOL.with(|f| f.set(true));
        loop {
            let idle_since = Instant::now();
            let mut spins = 0u32;
            while !self.has_work() {
                std::hint::spin_loop();
                spins += 1;
                if spins.is_multiple_of(1024) && idle_since.elapsed() > SPIN {
                    // Sleep until a job is published. The count is raised
                    // before the check so a dispatcher that publishes after
                    // the check sees it and wakes us.
                    let guard = self.sleep.lock().unwrap_or_else(|e| e.into_inner());
                    self.sleeping.fetch_add(1, SeqCst);
                    let guard = self
                        .wake
                        .wait_while(guard, |_| !self.has_work())
                        .unwrap_or_else(|e| e.into_inner());
                    self.sleeping.fetch_sub(1, SeqCst);
                    drop(guard);
                    break;
                }
            }
            self.work();
        }
    }

    /// Run `f(i)` for every `i` in `0..n`, on the pool and this thread, or
    /// on this thread alone if another thread's job has the pool: waiting
    /// for it would serialize work meant to overlap (a GPU thread uploading
    /// weights while the CPU computes experts).
    fn run<'a>(&self, n: usize, f: &'a (dyn Fn(usize) + Sync + 'a)) {
        let _guard = match self.dispatch.try_lock() {
            Ok(g) => g,
            Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => {
                (0..n).for_each(f);
                return;
            }
        };
        let epoch = unpack(self.state.load(Acquire)).0 + 1;
        // SAFETY: the previous job is finished (we hold the dispatch lock
        // and every dispatcher waits for its job), so no thread reads
        // `task` now. The lifetime is erased; `run` doesn't return until
        // every chunk has run, and no chunk can be claimed after that.
        unsafe {
            *self.task.get() = Some(std::mem::transmute::<
                &'a (dyn Fn(usize) + Sync + 'a),
                &'static Task,
            >(f) as *const Task);
        }
        self.done.store(0, Relaxed);
        self.panicked.store(0, Relaxed);
        self.state
            .store((epoch << (2 * IDX_BITS)) | ((n as u64) << IDX_BITS), SeqCst);
        if self.sleeping.load(SeqCst) > 0 {
            let _l = self.sleep.lock().unwrap_or_else(|e| e.into_inner());
            self.wake.notify_all();
        }
        IN_POOL.with(|p| p.set(true));
        self.work();
        IN_POOL.with(|p| p.set(false));
        while self.done.load(Acquire) < n {
            std::hint::spin_loop();
        }
        // SAFETY: all chunks are done; clear the dangling pointer.
        unsafe {
            *self.task.get() = None;
        }
        if self.panicked.load(Relaxed) > 0 {
            panic!("a parallel task panicked");
        }
    }
}

/// Run `f(i)` for every `i` in `0..n`, spread over the worker threads.
/// Inside another parallel call (or with one thread) it runs here instead.
fn for_each_index(n: usize, f: impl Fn(usize) + Sync) {
    if n <= 1 || n > MAX_CHUNKS || cpu_threads() <= 1 || IN_POOL.with(Cell::get) {
        (0..n).for_each(f);
        return;
    }
    Pool::get().run(n, &f);
}

/// One persistent thread for [`run_beside`]: a job slot, spinning for
/// [`SPIN`] after each job before it sleeps, like the pool's workers.
struct Helper {
    /// The job: set by the caller, taken and cleared by the helper.
    job: Mutex<Option<Box<dyn FnOnce() + Send + 'static>>>,
    pending: AtomicUsize,
    done: AtomicUsize,
    sleeping: AtomicUsize,
    wake: Condvar,
    /// One caller at a time.
    caller: Mutex<()>,
}

impl Helper {
    fn get() -> &'static Helper {
        static HELPER: OnceLock<&'static Helper> = OnceLock::new();
        HELPER.get_or_init(|| {
            let h: &'static Helper = Box::leak(Box::new(Helper {
                job: Mutex::new(None),
                pending: AtomicUsize::new(0),
                done: AtomicUsize::new(0),
                sleeping: AtomicUsize::new(0),
                wake: Condvar::new(),
                caller: Mutex::new(()),
            }));
            std::thread::Builder::new()
                .name("ssd-llm-helper".into())
                .spawn(move || h.serve())
                .expect("failed to start the helper thread");
            h
        })
    }

    fn serve(&self) {
        loop {
            let idle_since = Instant::now();
            let mut spins = 0u32;
            while self.pending.load(Acquire) == self.done.load(Acquire) {
                std::hint::spin_loop();
                spins += 1;
                if spins.is_multiple_of(1024) && idle_since.elapsed() > SPIN {
                    let guard = self.job.lock().unwrap_or_else(|e| e.into_inner());
                    self.sleeping.fetch_add(1, SeqCst);
                    let guard = self
                        .wake
                        .wait_while(guard, |j| j.is_none())
                        .unwrap_or_else(|e| e.into_inner());
                    self.sleeping.fetch_sub(1, SeqCst);
                    drop(guard);
                    break;
                }
            }
            let job = self.job.lock().unwrap_or_else(|e| e.into_inner()).take();
            if let Some(job) = job {
                // A panic is caught here and shows up as a missing result.
                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(job));
                self.done.fetch_add(1, Release);
            }
        }
    }
}

/// Run `a` on a helper thread while `b` runs on this one, and return both
/// results. For work that waits on something else, such as a GPU call,
/// next to CPU work: starting a thread for it costs about 0.2 ms on
/// Windows, more than the work. If the helper is busy with another
/// caller's job, `a` runs here after `b`.
pub fn run_beside<A: Send, B>(a: impl FnOnce() -> A + Send, b: impl FnOnce() -> B) -> (A, B) {
    let h = Helper::get();
    let Ok(_caller) = h.caller.try_lock() else {
        let rb = b();
        return (a(), rb);
    };
    let result: Mutex<Option<A>> = Mutex::new(None);
    {
        let result = &result;
        let job: Box<dyn FnOnce() + Send + '_> = Box::new(move || {
            let v = a();
            *result.lock().unwrap_or_else(|e| e.into_inner()) = Some(v);
        });
        // SAFETY: the lifetime is erased; this function waits below until
        // the helper has finished the job, so nothing it borrows is freed
        // while it runs.
        let job: Box<dyn FnOnce() + Send + 'static> = unsafe { std::mem::transmute(job) };
        let target = h.done.load(Acquire) + 1;
        *h.job.lock().unwrap_or_else(|e| e.into_inner()) = Some(job);
        h.pending.fetch_add(1, SeqCst);
        if h.sleeping.load(SeqCst) > 0 {
            let _l = h.job.lock().unwrap_or_else(|e| e.into_inner());
            h.wake.notify_all();
        }
        let rb = b();
        while h.done.load(Acquire) < target {
            std::hint::spin_loop();
        }
        let ra = result
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
            .expect("the helper's job panicked");
        (ra, rb)
    }
}

/// Disjoint chunks of a slice, handed to threads by index.
struct Chunks<T> {
    ptr: *mut T,
    len: usize,
    chunk: usize,
}

// SAFETY: each index gives a distinct, non-overlapping chunk, and each is
// taken by one thread only (`for_each_index` runs every index once).
unsafe impl<T: Send> Sync for Chunks<T> {}

impl<T> Chunks<T> {
    fn new(out: &mut [T], chunk: usize) -> Self {
        Self {
            ptr: out.as_mut_ptr(),
            len: out.len(),
            chunk,
        }
    }

    fn count(&self) -> usize {
        self.len.div_ceil(self.chunk)
    }

    /// # Safety
    /// Each `i` must be taken once, while the slice is borrowed.
    #[allow(clippy::mut_from_ref)]
    unsafe fn take(&self, i: usize) -> &mut [T] {
        let start = i * self.chunk;
        let end = (start + self.chunk).min(self.len);
        // SAFETY: in bounds, and disjoint from every other index's chunk.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.add(start), end - start) }
    }
}

/// Split `out` into contiguous ranges and run `f(first_index, range)` on
/// each, in parallel when `work` is large.
pub fn par_rows<T: Send, F>(out: &mut [T], work: usize, f: F)
where
    F: Fn(usize, &mut [T]) + Sync,
{
    par_rows_by(out, 1, work, f)
}

/// Like [`par_rows`], but a row is `row_len` consecutive elements of `out`;
/// chunks never split a row, and `f` receives the index of its first row.
pub fn par_rows_by<T: Send, F>(out: &mut [T], row_len: usize, work: usize, f: F)
where
    F: Fn(usize, &mut [T]) + Sync,
{
    let row_len = row_len.max(1);
    let rows = out.len() / row_len;
    let threads = if work < PAR_MIN_WORK {
        1
    } else {
        cpu_threads().min(rows.div_ceil(16)).max(1)
    };
    if threads <= 1 {
        f(0, out);
        return;
    }
    let chunk_rows = rows.div_ceil(threads * CHUNKS_PER_THREAD).max(1);
    let chunks = Chunks::new(out, chunk_rows * row_len);
    // SAFETY: every index is run once, while `out` is borrowed.
    for_each_index(chunks.count(), |i| {
        f(i * chunk_rows, unsafe { chunks.take(i) })
    });
}

/// Like [`par_rows_by`], for a few heavy items (such as attention heads)
/// rather than many light rows: tasks may hold as little as one item.
pub fn par_items<T: Send, F>(out: &mut [T], item_len: usize, work: usize, f: F)
where
    F: Fn(usize, &mut [T]) + Sync,
{
    let item_len = item_len.max(1);
    let items = out.len() / item_len;
    let threads = cpu_threads();
    if work < PAR_MIN_WORK || items <= 1 || threads <= 1 {
        f(0, out);
        return;
    }
    let per_task = items.div_ceil(threads);
    let chunks = Chunks::new(out, per_task * item_len);
    // SAFETY: every index is run once, while `out` is borrowed.
    for_each_index(chunks.count(), |i| {
        f(i * per_task, unsafe { chunks.take(i) })
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_par_items_covers_every_item_once() {
        // 32 items of 128, enough work to split: every item written once,
        // with the right index.
        let mut out = vec![0usize; 32 * 128];
        par_items(&mut out, 128, PAR_MIN_WORK, |first, ys| {
            for (j, item) in ys.chunks_mut(128).enumerate() {
                for v in item {
                    *v += first + j + 1;
                }
            }
        });
        for (i, item) in out.chunks(128).enumerate() {
            assert!(item.iter().all(|&v| v == i + 1), "item {i}");
        }
    }

    #[test]
    fn test_nested_and_repeated_calls() {
        // Many calls in a row (late workers must not run an old job), with
        // a parallel call nested in each task (it runs serially).
        for round in 0..200 {
            let mut out = vec![0usize; 64 * 1024];
            par_rows(&mut out, PAR_MIN_WORK, |first, ys| {
                let mut inner = vec![0u8; 4096];
                par_rows(&mut inner, PAR_MIN_WORK, |_, b| b.fill(1));
                assert!(inner.iter().all(|&b| b == 1));
                for (j, y) in ys.iter_mut().enumerate() {
                    *y = first + j + round;
                }
            });
            assert!(out.iter().enumerate().all(|(i, &y)| y == i + round));
        }
    }

    #[test]
    fn test_run_beside_runs_both_and_borrows() {
        let data: Vec<u64> = (0..1000).collect();
        for round in 0..300u64 {
            let (a, b) = run_beside(
                || data.iter().sum::<u64>() + round,
                || data.iter().rev().take(10).sum::<u64>(),
            );
            assert_eq!(a, 499_500 + round);
            assert_eq!(b, (990..1000).sum::<u64>());
        }
        // Nested: the helper is busy, so the inner call runs inline.
        let (a, b) = run_beside(|| run_beside(|| 1, || 2), || 3);
        assert_eq!((a, b), ((1, 2), 3));
    }

    #[test]
    fn test_calls_from_several_threads() {
        std::thread::scope(|s| {
            for t in 0..4 {
                s.spawn(move || {
                    for _ in 0..50 {
                        let mut out = vec![0usize; 8192];
                        par_rows(&mut out, PAR_MIN_WORK, |first, ys| {
                            for (j, y) in ys.iter_mut().enumerate() {
                                *y = (first + j) * t;
                            }
                        });
                        assert!(out.iter().enumerate().all(|(i, &y)| y == i * t));
                    }
                });
            }
        });
    }

    #[test]
    fn test_par_rows_by_covers_every_row_once() {
        // Uneven: 1001 rows of 3, enough work to use several threads.
        let mut out = vec![0u32; 1001 * 3];
        par_rows_by(&mut out, 3, PAR_MIN_WORK, |first, chunk| {
            assert_eq!(chunk.len() % 3, 0);
            for (i, row) in chunk.chunks_mut(3).enumerate() {
                row.fill((first + i) as u32 + 1);
            }
        });
        for (r, row) in out.chunks(3).enumerate() {
            assert_eq!(row, [r as u32 + 1; 3]);
        }
    }
}

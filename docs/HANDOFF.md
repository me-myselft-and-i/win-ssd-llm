# Handoff: feat/multi-gpu (2026-12-17)

Where the work stands and how to pick it up again. Delete this file before the branch is merged.

## State

- Branch `feat/multi-gpu`, not pushed, no PR yet. Base: `main` at `b4bc1e1`.
- Everything is committed. The CHANGELOG `## Unreleased` section describes every change in detail; this file only summarizes.
- Last full check (2026-12-17, RTX 5070 Laptop 8 GB, Windows):
  - `cargo fmt --check`: ok.
  - `cargo clippy --all-targets -- -D warnings`: clean, with and without `--features cuda`.
  - `cargo test --release --features cuda`: 570 passed. With `SSD_LLM_CUDA_DEVICE=0,0`: 570 passed.
  - `cargo test --release`: 548 passed.
  - No "skipping" lines in the CUDA test output. A failed GPU self-test makes every CUDA test skip silently, so always grep for that.

## CUDA graph for the Llama decode (branch `feat/llama-cuda-graph`)

Done 2026-12-17 evening while the user was away, on a branch made from `feat/multi-gpu` at `be8f054`, committed there as `perf: run the Llama-family GPU decode as a CUDA graph`. Not pushed. Changes are in `src/cuda/backend.rs`, `src/cuda/kernels.cu`, `src/inference/transformer.rs` (test) and `CHANGELOG.md` (the first Performance entry describes it).

- `decode_dev` now uploads the tokens and `[position, cached rows]` into buffers kept in `GpuKv` (`DecodeWork`). `decode_encode` queues the kernels, which read the position from device memory. The first call for each token count captures a graph (`GpuKv::graphs`), and later calls replay it. The graph is captured again when `cache.evictions()` changes or `ensure_kv` reallocates (which resets `GpuKv`).
- Kernels: `rope_pairs` and `attn_decode` gained an optional `const int*` added to pos/seq_len, and the new `kv_append` replaces the 4 `memcpy_dtod` per layer. `ffn_dev_q` was split, so `ffn_dev_in` works in caller buffers.
- Results, all with the text identical to the build without graphs:

  | Model | Before | After |
  |---|---|---|
  | TinyLlama Q4_K_M | 160 tok/s | 234 tok/s |
  | TinyLlama Q8_0 | 143 tok/s | 186 tok/s |
  | Mistral 7B | | +7% |
  | Llama 2 7B | | unchanged |

  - Llama 2 with a TinyLlama draft, K3: 2.0–2.7 s vs 2.5–2.7 s plain, faster on all 4 prompts.
  - Speculative output equals normal output: 18/18.
  - Same text with `SSD_LLM_CUDA_DEVICE=0,0` and with `--gpu-layers 12`.
- Checks: fmt, clippy (with and without cuda) clean; tests 570 / 570 (`0,0`) / 548 pass. The test asserts that graphs were captured and that replays are bit-exact.
- Not yet merged into `feat/multi-gpu`; decide whether it goes into that PR or its own.
- **Second commit (2026-12-18): the output head in the graph.**
  - `CudaGpu::decode_with_head` runs the final norm and the vocabulary projection in the same graph, when every layer runs on the GPU that keeps the head.
  - `transformer::decode_on_gpus` is the one GPU-layers helper for both `forward_pass` and `batch_forward_logits`; it returns the logits when the head ran.
  - The run loop, `StreamingGenerator` and speculative decoding use those logits, and otherwise fall back to `OutputHead::logits`.
  - Results: plain decoding +1–2%; speculative decoding with K3 6–10% faster on 3 of 4 prompts.
  - Speculative output equals normal output: 24/24 (Llama 2 and Mistral targets).
  - All test suites pass; clippy and fmt are clean.

## What the branch contains

1. **Several GPUs for one model** (`src/cuda/placement.rs`, `src/cuda/mod.rs`). Layers fill the GPU with the most free VRAM first. Each GPU has its own context, weight cache and KV copy. `SSD_LLM_CUDA_DEVICE` and `SSD_LLM_CUDA_VRAM_MB` take lists. All GPUs are used by default.
2. **Review fixes:**
   - The output head is quantized in VRAM on the first GPU with room, instead of fp16 on GPU 0.
   - `SSD_LLM_HOT_EXPERTS=0` means off.
3. **Speculative decoding:**
   - Fixed at temperature 0.
   - Drafts are checked in one batched target pass (`transformer::batch_forward`, `CudaGpu::decode_tokens`).
   - Top-k/top-p are applied (`ProbFilter`).
   - `prefill_prompt` is shared with normal decoding.
   - `--draft-ahead` defaults to 3.
4. **`serve --draft-model` works.** `--max-batch`, `server.max_batch` and `batch_scheduler.rs` are removed; old configs still load.
5. **Int8 (dp4a) quantized matmul kernels for every token count** (`mmq1/2/4/8_*` in `src/cuda/kernels.cu`):
   - Each token's arithmetic is the same whether it is decoded alone or in a batch. So at temperature 0, speculative output equals normal output, bit for bit.
   - Checked on 30/30 runs: Llama 2 Q4_0, Mistral Q4_K_M and TinyLlama Q8_0 targets, draft lengths 2, 3 and 5.

## Known limits and open questions

- **Not run on two physical GPUs.** Multi-GPU was only tested with one GPU listed twice (`SSD_LLM_CUDA_DEVICE=0,0`). Testing it on real hardware is the main thing left before a PR.
- **Gemma 4's whole-token decode needs the model on one GPU.** It is a captured CUDA graph and keeps the float one-token kernels (`launch_w_float`), because the int8 path allocates on every call. MoE experts (`gmatvec_*`) also stay float. Untested combination: no Gemma 4 file on this machine.
- **Normal decoding text changed slightly** compared with the float kernels. Int8 rounding moves logits by up to a few tenths, so text at temperature 0 can differ where the two best tokens are nearly tied. Compared with the float build:

  | Model | Prompts with identical text |
  |---|---|
  | Llama 2 | 4 of 6 |
  | Mistral | 5 of 6 |
  | TinyLlama | 2 of 6 |

  The differences were checked to be near ties. Going back to float for one token would break the speculative == normal guarantee.
- **The draft model is now the limit for speculative decoding.** TinyLlama takes about 6 ms per token (mostly kernel launches) against Llama 2 7B's 17 ms. TinyLlama-Chat often disagrees with base Llama 2; on the story prompt only 40% of drafts were accepted.

## Next steps, roughly in order

1. Test multi-GPU on a machine with two NVIDIA GPUs:
   - Check that the output matches one GPU.
   - Check the placement printout.
   - Check speed.
2. Open the PR for `feat/multi-gpu`. Delete this file first.
3. Optional speed work:
   - ~~Capture the Llama-family decode in a CUDA graph~~: done on `feat/llama-cuda-graph` (see above).
   - ~~The output head in the graph~~: done on `feat/llama-cuda-graph` (see below).
   - Try a draft that matches the target better: a base TinyLlama rather than the Chat model, or a same-family draft.
4. RAM plan (`docs/ram-utilization-plan.md`): items 1–3 are done (3 is opt-in). Items 4 (preload/keep the model in RAM), 5 (remember conversations) and 6 (several models in one server) remain.

## How to resume

- **Build:** `cargo build --release --features cuda`.
- **Models:** in `models/`, which is not in git:
  - `llama-2-7b.Q4_0.gguf`
  - `mistral-7b-instruct-v0.2.Q4_K_M.gguf`
  - `tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf` and `.Q8_0.gguf`
  - `deepseek-coder-v2-lite/`, `glm-4.7-flash/`, `glm/`, `qwen3-coder-next/`
- **Speculative output equals normal output:**

  ```
  python scripts/spec_match.py llama-2-7b.Q4_0.gguf tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf 2,3,5
  ```

  Prints `N/N identical`.
- **Speculative speed:** `python scripts/spec_speed.py` gives the median decode ms over 3 runs, normal vs K3, Llama 2 with a TinyLlama draft.
- **Kernel micro-benchmark:**

  ```
  cargo test --release --features cuda bench_quant_tokens -- --ignored --nocapture
  ```

  The `f1` column is the float one-token kernel.
- **Benchmark noise:** the laptop is noisy (±30%). Compare best-of-N, or alternate runs of the two builds.
- **Windows tip:** when editing files with Python, write UTF-8 explicitly; the cp1252 default mangles characters like `×`.

# Plan: make better use of system RAM

**Status:** items 1, 2 and 3 done (2026-12-12; 3 is opt-in); items 4–6 planned. Written 2026-12-12, after the Qwen3.5 GPU projections (#15) and QSA sparse attention (#19) landed.

**Target machine:** 96 GB RAM, RTX 5070 Laptop with 8 GB VRAM (about 5.8 GB usable as weight cache), 16 cores, Windows 11. The ideas apply to any machine where RAM is much larger than VRAM.

## The problem

ssd-llm was built to stream models that don't fit in RAM from the SSD. On a machine with a lot of RAM, it leaves most of that RAM to the operating system: it memory-maps the GGUF files and relies on the file cache. As a result:

- **The Llama path wastes RAM and bandwidth.** It decodes every layer that doesn't fit in VRAM to f32 and caches it in a `LayerCache` limited by `--memory-budget` (default 8 GB). Mistral 7B Q4_K_M is 4.4 GB on disk but 29 GB as f32. CPU decoding speed is limited by memory bandwidth, and f32 weights mean reading 6–7× more bytes per token than the 4-bit originals.
- **Nothing decides what lives where.** Weights end up in VRAM if they fit in the CUDA weight cache, and otherwise run on the CPU from whatever the OS has cached. There is no deliberate GPU/CPU split, and MoE experts never use the GPU.
- **Cold starts and page trimming.** The first tokens wait on SSD reads. The only prefetch hints (`madvise` in `src/model/loader.rs`) are Unix-only, so on Windows nothing preloads or protects the model's pages.
- **Small, fixed caches.** The server keeps 2 GiB of Qwen-path conversation checkpoints (`CONVERSATION_CACHE_BYTES` in `src/api/server.rs`), and each server runs one model.

## Current state, with code pointers

| Area | Where | What it does today |
|---|---|---|
| Llama path, CPU layers | `src/ssd/streamer.rs` (`load_layer`, `load_tensor_f32`), `src/model/cache.rs` (`CachedLayer { tensors: HashMap<String, Vec<f32>> }`, `LayerCache`) | Decodes each layer to f32 and caches it, LRU, within `--memory-budget` |
| Llama path, GPU layers | `src/inference/transformer.rs` (`gpu_layer`, `GpuLayer`), `CudaGpu::decode_token` | A layer whose quantized matrices all fit in VRAM runs there; if every layer fits, decode is one GPU round trip per token |
| Qwen path | `src/inference/qwen3next.rs` | Reads 4-bit weights straight from the memory-mapped files (`matvec_many`/`matmul_many`, `qdot` AVX2 kernels). With CUDA, `project()` and `Dense::forward` put the attention and DeltaNet projections, dense FFNs and output head in VRAM. Experts always run on the CPU |
| VRAM weight cache | `src/cuda/cache.rs`, `src/cuda/backend.rs` | Budget = free VRAM − 1 GiB (`SSD_LLM_CUDA_VRAM_MB` overrides). Admits while there's room and never evicts weights still in use, so it doesn't thrash |
| Conversation reuse | `qwen3next::CheckpointCache`, server `CONVERSATION_CACHE_BYTES = 2 << 30` | Keeps state after recent prompts and replies, so a resent conversation is only processed from where it changed |
| Llama prompt cache | `--prompt-cache`, `src/inference/prompt_cache.rs` | Optional KV-state reuse for the Llama path |

## The plan, in order of payoff

### 1. Keep the Llama path's CPU weights quantized

**What:** Layers that don't fit in VRAM should stay in their GGUF block format in RAM, and run through the same quantized CPU kernels the Qwen path uses (`qdot`, and `matvec_many`/`matmul_many` in `qwen3next.rs`), instead of being decoded to f32.

**Why:** It cuts RAM per layer by 6–7× for 4-bit models, and per-token memory traffic by the same factor. CPU decoding speed is limited by that traffic, so large Llama models get faster and several fit in RAM at once.

**Where:**
- `CachedLayer` would hold borrowed quantized matrices (or nothing at all, reading straight from the mmap as the Qwen path does) instead of `Vec<f32>`.
- The CPU forward functions in `transformer.rs` would call the quantized matvec/matmul.
- The shared kernels should move out of `qwen3next.rs` into a common module.

**Done when:**
- Mistral 7B Q4_K_M with `SSD_LLM_NO_CUDA=1` uses about 4–5 GB instead of about 29 GB, decodes faster than today, and gives the same output at temperature 0 (or within float tolerance, with the reason noted).
- Types without a quantized CPU kernel still work, falling back to decoding per row.

**Result (done):** Dense layers read their weights straight from the mmap (`CpuQLayer` in `transformer.rs`; kernels moved to `src/inference/qmatmul.rs`), so `CachedLayer` is only used by MoE models, LoRA and Metal. Mistral 7B Q4_K_M, `SSD_LLM_NO_CUDA=1`: private memory 26.6 → 0.5 GB (4.5 GB working set), decode 0.9 → 5.5 tok/s, identical output at temperature 0. Llama 2 7B Q4_0 (no direct-dot kernel, rows decoded): 24.7 → 0.55 GB, 1.8 → 2.2 tok/s, identical output. Not converted yet: `perplexity` and the unused `BatchScheduler`, which still load f32 layers. A Q4_0/Q8_0 AVX2 kernel in `qdot.rs` would speed up those formats.

### 2. Split a model between GPU and CPU on purpose

**What:** For models larger than VRAM, choose at load time which whole layers go to VRAM, as many as fit in the weight-cache budget, and run the rest on the CPU from RAM. This is like llama.cpp's `-ngl`, with an option to set the number of layers by hand.

**Why:** Streaming weights over PCIe every token is slower than the CPU reading them from RAM. A fixed split uses both devices without moving weights after the first upload.

**Where:**
- The Llama path already offloads whole layers that fit (`gpu_layer`). It needs a planned split, chosen once by budget and layer size, instead of first-come admission. It also needs a `decode_token` variant that runs a range of layers on the GPU and hands the hidden state to the CPU for the rest.
- The Qwen path needs the same per-layer planning. Today it decides per matrix.

**Done when:** a model about 2× VRAM size (e.g. a 13B–14B Q4, or a 70B Q4 for the large case) runs faster with the split than either all-CPU or the current behaviour, with the split printed at startup.

**Result (done):** The split is planned once per model (`gpu_split` in `transformer.rs`, stored on `SsdStreamer`; `plan_gpu_layers` in `qwen3next.rs`), limited by `--gpu-layers N` / `SSD_LLM_GPU_LAYERS`, and printed at startup. `decode_token` runs a leading range of layers. No Llama-family model on this machine is larger than VRAM, so "2× VRAM" was simulated with Mistral 7B Q4_K_M and `SSD_LLM_CUDA_VRAM_MB=2048` (16 of 32 layers fit): decode 4.7–9.6 tok/s with the split, against 1.9–3.2 on the old behaviour and 2.6–3.0 all on the CPU (on battery power, so absolute numbers vary). Output is identical. On the Qwen path, qwen3.5:9b with a 2.5 GB cache splits 20/12 and generates at about the old speed (7.6 vs 7.4 tok/s): it already used the GPU per matrix, so planning there mostly adds the limit, the printout and an up-front upload. A real 13B–14B model is still worth testing.

### 3. MoE: hot experts in VRAM, the rest in RAM

**What:** A three-tier home for expert weights:
- **VRAM** holds the most-used experts, chosen by counting how often the router picks each expert per layer, and revised from time to time.
- **RAM** holds all the others. They are computed on the CPU, without being copied to the GPU.
- **SSD** is only for models bigger than RAM, through the existing memory mapping.

**Why:** Qwen3-Coder-Next uses 10 of 512 experts per token, and usage is skewed. Fiddler and PowerInfer, which use this layout (CPU computes cold experts, GPU keeps hot ones), report several-times speed-ups over CPU-only on consumer GPUs.

**Where:**
- `moe` and `moe_batch` in `qwen3next.rs`: split the chosen experts into GPU-resident and CPU ones, and run both groups at the same time.
- Expert slices are rows of the packed `ffn_*_exps` tensors (`QMat::rows`), so each can be a `QMatrix` in the CUDA cache.
- This needs an admission policy driven by usage counts rather than first use.

**Done when:**
- Qwen3-Coder-Next decode improves clearly over the current 9.7 tok/s.
- Output is unchanged within float tolerance.
- The VRAM budget is respected alongside the projections already resident.

**Result (done, opt-in):** `SSD_LLM_HOT_EXPERTS=auto|N` keeps up to N experts per layer in VRAM (`src/inference/hot_experts.rs`: decayed pick counts, an expert replaces the coldest resident one only when it leads it by a margin, at most 1 upload per layer per token and 8 per prompt). `moe` splits the routes, runs the resident experts plus the shared expert on the GPU with grouped kernels (`CudaGpu::experts_q`, three launches per 16 experts) on a helper thread, and the others on the CPU at the same time. Output is identical. Measured on Qwen3-Coder-Next, 200 tokens:
- Only about 32 experts per layer fit beside the projections. They cover about 50% of picks: within a prompt usage is skewed, but only about 11% of the hot set carries over between prompts.
- With 16 CPU threads it is neutral (13.8–14.2 vs 14.0–14.3 tok/s off), so it is off by default. With 8 threads it helps (14.5 vs 13.0).
- Profiling it found the real costs: the rayon pool's wake-up (0.15–0.35 ms per call), a thread spawned per call, and one GPU launch per matrix. Fixing those took decode from 10.6 to 14.3 tok/s with hot experts off.
- For item 4: only about 24 of the 48 GB of mapped files was in the working set during decode. Touching every page first raised decode from 13.0 to 14.6 tok/s, so preloading should help on its own.

### 4. Preload and keep the model in RAM

**What:** A `--preload` option (and server setting) that reads every model file at startup, at SSD speed, and keeps the pages resident. On Windows: `PrefetchVirtualMemory` to read, `SetProcessWorkingSetSizeEx` to raise the minimum working set, and `VirtualLock` on the mapped ranges. On Unix: `madvise(MADV_WILLNEED)` and optionally `mlock`.

**Why:**
- It removes the slow first tokens that wait on SSD reads.
- It stops Windows trimming the model's pages under memory pressure.
- Qwen3-Coder-Next (45 GB) and Qwen3.5 9B (5 GB) both fit in 96 GB with room to spare.

**Where:** `src/model/loader.rs` (`MmapLoader`) and `src/model/split_gguf.rs`, which map the files. The CLI and server would each get an option.

**Risks:**
- Locking needs a working-set quota and can fail. It should then warn and continue unlocked.
- Locking more than RAM allows must be refused up front, with the sizes in the message.

**Done when:** the first reply after startup is as fast as later ones, and `models`/`info` show how much would be preloaded.

### 5. Spend RAM on remembering conversations

**What:**
- Make the Qwen-path conversation cache size configurable (e.g. `--conversation-cache 16G`), with a default that scales with free RAM instead of a fixed 2 GiB.
- For the Llama path, consider the same checkpoint approach in place of, or alongside, `--prompt-cache`, and allow the KV cache to be held in RAM for long contexts.

**Why:** Chat clients resend the whole conversation with every message. More cache means more conversations or users stay warm, so their history isn't processed again.

**Where:** `CONVERSATION_CACHE_BYTES` and the `CheckpointCache` setup in `src/api/server.rs`, and the `serve` arguments in `src/main.rs`.

**Done when:** with the cache raised, alternating between several long conversations doesn't reprocess their history. The server log's "reused N tokens" lines show it.

### 6. Several models in one server

**What:**
- Load several models at once and route each request by its `model` field, as Ollama does.
- List them all in `/api/tags` and `/v1/models`, and evict by an LRU policy within a RAM budget.

**Why:**
- RAM can hold, say, Qwen3.5 9B, Qwen3-Coder-Next and a small model together, so clients can switch models without restarting.
- It also allows speculative decoding across models: a small draft model on the GPU proposes tokens, and the large model in RAM checks several at once.

**Where:** `ModelContext` and `ServerConfig` in `src/api/server.rs` are single-model today. Model names already resolve through `model::ollama` and the paths `ssd-llm models` lists.

**Done when:**
- Requests naming different loaded models are answered by the right model.
- Requests for unknown models get a clear error.
- `/api/ps` shows what is loaded.

## Suggested order

1. **#1 and #2 first:** they give the largest speed-up for models that don't fit in VRAM, and #2 builds on #1's quantized CPU path.
2. **#3 next:** it's the largest win for the MoE models, but the most work.
3. **#4 and #5:** small, independent, and can be done any time.
4. **#6:** a server redesign. It's worth doing once the single-model paths are fast.

## What helps today, without code changes

- **Llama-family models:** pass `--memory-budget 64G` (or similar) so f32 layers aren't evicted and decoded again. The default is 8 GB.
- **Qwen-family models:** leave RAM free. The OS file cache keeps the model's pages after the first pass.

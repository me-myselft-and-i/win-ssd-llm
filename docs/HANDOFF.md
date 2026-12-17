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
   - Capture the Llama-family decode in a CUDA graph, as Gemma 4 already does. This cuts launch cost, which is what limits a small draft model. It needs the int8 path's per-call allocations moved to persistent buffers first.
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

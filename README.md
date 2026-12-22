# ssd-llm 🚀

[![Buy Me A Coffee](https://img.shields.io/badge/Buy%20Me%20A%20Coffee-support-FFDD00?logo=buymeacoffee&logoColor=black)](https://buymeacoffee.com/redbasecap)

**Run 70B+ LLMs on Apple Silicon by using SSD as extended memory.**

Intelligent layer streaming and caching for Mac — no need for 128GB RAM.

## The Problem

Large language models like LLaMA 70B require ~40GB+ RAM even with 4-bit quantization. Most MacBooks have 16–36GB unified memory. You either:
- Can't run the model at all
- Use llama.cpp's mmap, which thrashes your SSD with no intelligence
- Accept terrible performance from OS swap pressure

## The Solution

**ssd-llm** treats your fast Apple SSD as an intelligent extension of RAM:

```
┌─────────────┐     ┌──────────────┐     ┌───────────┐
│  SSD (2TB)  │────▶│ Smart Cache  │────▶│ Metal GPU │
│  Model File │     │ (Layer Pool) │     │ Inference  │
└─────────────┘     └──────────────┘     └───────────┘
                     ▲                    │
                     │    Prefetch        │ Compute
                     └────────────────────┘
```

Instead of loading the entire model, **ssd-llm** streams transformer layers on-demand from SSD to unified memory, computes them, and frees the memory. Predictive prefetching ensures the next layer is already loading while the current one is being computed.

## Key Features

- **🧱 Layer-Level Streaming** — Only 1-2 transformer layers in RAM at once
- **🔮 Predictive Prefetching** — Next layer loads asynchronously via `madvise(MADV_WILLNEED)` while GPU computes
- **📦 Smart LRU Cache** — Frequently used layers (embeddings, early attention) stay pinned in RAM
- **🗺️ mmap + madvise** — OS-level memory-mapped files with intelligent page hints
- **⚡ Metal Compute** — SIMD-optimized matmul, softmax, RoPE, RMSNorm with Metal shader foundation
- **📄 GGUF Support** — Compatible with llama.cpp quantization formats (Q4_0, Q8_0, F16, F32)
- **🔤 BPE Tokenizer** — Full Byte-Pair Encoding with SentencePiece support from GGUF vocabulary
- **🔌 Ollama-compatible API** — Drop-in replacement server with OpenAI-compatible endpoint
- **📡 Streaming** — Real-time token-by-token streaming via chunked transfer (Ollama) and SSE (OpenAI)
- **🎯 Speculative Decoding** — Use a small draft model to propose tokens, verified by the target model for 2-3x speedup
- **📦 Batch Prefill** — Layer-major prompt processing: each layer loaded once for all prompt tokens, minimizing SSD reads
- **🎛️ Adaptive Draft Length** — Dynamically adjusts speculation depth K based on rolling acceptance rate
- **📦 Prompt Prefix Caching** — Reuse KV cache states for repeated prompt prefixes (system prompts, templates), with persistent disk storage for instant warm-up across server restarts
- **🔄 Continuous Batching** — Handle multiple concurrent requests, share layer loads across sequences
- **🔀 Tensor Parallelism** — Split matmul across multiple threads for better GPU/CPU utilization
- **🪟 Sliding Window Attention** — Limit attention to recent W tokens with optional sink tokens for bounded memory
- **🔗 GQA Optimization** — Grouped-Query Attention with batched KV loads, auto-detected from model config
- **💾 Memory-Mapped KV Cache** — Spill KV cache to SSD via mmap when RAM is exhausted, enabling ultra-long contexts
- **⚡ Flash Attention** — Memory-efficient fused attention kernel using online softmax (O(1) extra memory per head)
- **📊 Structured Benchmark Suite** — JSON-exportable benchmarks with cold/warm/streaming scenarios for CI/CD
- **🏥 Health & Metrics API** — `/health` and `/metrics` endpoints with Prometheus-compatible output for production monitoring
- **📥 Model Downloader** — `ssd-llm pull` to download GGUF models from Hugging Face with resume support
- **⚙️ Configuration File** — TOML config file support for persistent settings
- **🛑 Graceful Shutdown** — Signal handling (SIGINT/SIGTERM) for clean server shutdown
- **🔧 CORS Support** — Full CORS preflight handling for browser-based clients
- **📄 PagedAttention** — vLLM-style paged KV cache: fixed-size blocks allocated on-demand, copy-on-write for beam search/parallel sampling, near-zero memory waste, sequence forking
- **💾 SSD Block Swapping** — Automatic swap-out of cold KV cache blocks to SSD under memory pressure, LRU-based eviction, transparent swap-in on access, prefetch support, swap file with slot reuse
- **🗜️ Quantized Block Swapping** — INT8 per-row quantization of KV cache blocks before writing to SSD, reducing I/O bandwidth by ~4x with minimal accuracy loss, configurable via `--swap-quantize`
- **🧮 Embeddings API** — OpenAI-compatible `/v1/embeddings` endpoint with L2-normalized vectors for RAG pipelines
- **📋 Models Listing** — OpenAI-compatible `/v1/models` endpoint for client discovery
- **🎭 Chat Templates** — Auto-detected formatting for Llama 2, Llama 3, Mistral, Gemma, Phi-3, ChatML, and raw mode
- **🛑 Stop Sequences** — Early generation termination on configurable stop strings
- **🔁 Repetition Penalties** — Repetition, frequency, and presence penalties to reduce repetitive output
- **🔢 Complete K-Quant Family** — GPU-accelerated dequantization for all K-quants (Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_K) via Metal shaders, plus CPU fallback
- **🗜️ KV Cache Quantization** — INT8 per-row quantized KV cache for 4x memory reduction, enabling much longer context windows
- **📐 RoPE Scaling** — Linear, NTK-aware, and YaRN scaling methods for extended context windows beyond training length
- **🎲 Min-P Sampling** — Adaptive probability filtering that scales with model confidence for better quality/diversity trade-off
- **✂️ Tail-Free Sampling (TFS)** — Second-derivative based tail removal for cleaner distributions than top-p
- **🎯 Mirostat v1 & v2** — Adaptive perplexity-controlled sampling that maintains target surprise level for coherent text
- **💬 Interactive Chat** — `ssd-llm chat` for multi-turn conversations with history, undo, system prompts, and streaming output
- **📋 JSON Mode** — `response_format: { type: "json_object" }` for guaranteed valid JSON output via grammar-constrained generation
- **🔗 LoRA Adapters** — Load LoRA adapters from GGUF files at inference time with configurable scaling, support for multiple simultaneous adapters
- **🛠️ Function Calling / Tool Use** — OpenAI-compatible `tools` parameter with function definitions, `tool_choice` control, parallel tool calls, argument validation, and multi-turn tool result messages
- **🧩 Mixture of Experts (MoE)** — Sparse expert routing for models like Mixtral 8x7B/8x22B: top-K gating, SSD-friendly on-demand expert loading, batch expert pre-selection, Metal gating shader
- **📝 GBNF Grammar Constraints** — llama.cpp-compatible grammar-constrained generation for arbitrary structured output (SQL, XML, custom formats)
- **👁️ Vision/Multimodal** — CLIP ViT encoder for LLaVA-style image understanding, OpenAI-compatible image_url content, base64 and URL image input
- **🧬 I-Quant Support (IQ2_XXS, IQ2_XS, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS)** — Importance-matrix quantization dequantization with grid lookup tables and non-linear LUTs, CPU + Metal GPU kernels, for higher quality-per-bit than traditional K-quants
- **📊 Perplexity Evaluation** — `ssd-llm perplexity` measures model quality with sliding-window NLL computation, per-chunk stats, JSON output for CI/CD, quantization quality comparison
- **🧠 Adaptive Memory Pressure** — Real-time macOS VM pressure monitoring via `host_statistics64`, automatic cache budget scaling (100%→25%), smart prefetch throttling, Prometheus metrics for memory state
- **🔗 Fused Residual + RMSNorm** — Single GPU dispatch combines residual connection add with RMSNorm sum-of-squares computation, eliminating one full memory pass over the hidden state per transformer layer
- **🔢 BF16 & F16 Matvec** — Native BF16 (brain float 16) and F16 (IEEE 754 half) matrix-vector multiply on CPU and Metal GPU, enabling direct inference from unquantized model weights without dequantization overhead
- **📌 Adaptive Layer Pinning** — Automatic hot-layer detection: tracks per-layer access frequency with exponential decay, auto-pins the N hottest layers in RAM (e.g., embeddings, early attention), configurable via `--adaptive-pin N`
- **📏 Criterion Benchmarks** — Reproducible micro-benchmarks for core operations (softmax, matvec, RoPE, RMSNorm)
- **⚡ Fused RMSNorm + Output Projection** — Single GPU dispatch combines final layer normalization with vocabulary projection, eliminating intermediate buffer allocation and one full memory pass over the hidden state per generated token
- **🔗 Fused Post-Attention Residual + FFN Norm** — Single logical operation combines attention residual connection with FFN input normalization, eliminating per-layer hidden state clones and 2 memory passes per transformer layer

## Installation

### Prerequisites

You need [Rust](https://www.rust-lang.org/tools/install) installed:

```bash
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
```

Make sure `~/.cargo/bin` is in your PATH (restart your terminal or run `source ~/.cargo/env`).

### Build & Install

```bash
# Clone the repo
git clone https://github.com/quantumnic/ssd-llm.git
cd ssd-llm

# Build and install to ~/.cargo/bin (available as `ssd-llm` globally)
cargo install --path .

# Verify
ssd-llm --help
```

Or build without installing:

```bash
cargo build --release
# Binary at: ./target/release/ssd-llm
```

### NVIDIA GPUs (Windows / Linux)

Metal is macOS-only. On Windows and Linux, build with the `cuda` feature to offload work to an NVIDIA GPU:

```bash
cargo build --release --features cuda
```

- **Build:** needs no CUDA Toolkit. The CUDA driver and NVRTC are loaded at runtime, and a binary built this way still runs on the CPU on machines without an NVIDIA GPU.
- **Run:** needs an NVIDIA driver with CUDA 13 support (R580 or newer) and [CUDA Toolkit](https://developer.nvidia.com/cuda-downloads) 13.x, which provides NVRTC to compile the kernels to native code for your GPU at startup. The toolkit may be newer than the driver. `CUDA_PATH`'s `bin` folders are searched automatically.
- **What runs on the GPU:** the large matrix-vector products: the Q/K/V and attention output projections, the SwiGLU feed-forward and the vocabulary projection. Norms, RoPE and attention scores stay on the CPU, where they're cheaper than a PCIe round trip.
- **VRAM:** Q4_0, Q8_0, Q4_K, Q5_K and Q6_K weights are kept in VRAM in their original quantized form and decoded inside the matmul kernels, so a 4.4 GB Mistral 7B Q4_K_M file takes about 4.4 GB of VRAM. Other types are converted to fp16. Windows' "Shared GPU memory" is not used: it is system RAM read over PCIe, which is slower than the CPU reading it directly.
- **GPU/CPU layer split:** when the model is loaded, its layers are put in VRAM in order until the next one doesn't fit. Those first layers run on the GPU and the rest on the CPU, which reads their quantized weights straight from the memory-mapped file. `--gpu-layers N` (or `SSD_LLM_GPU_LAYERS=N`) runs at most the first N layers on the GPU, like llama.cpp's `-ngl`; `--gpu-layers 0` runs everything on the CPU. The split is printed at startup, e.g. `GPU/CPU split: layers 0..16 on the GPU (as many as fit), 16 on the CPU`.
- **Several GPUs:** all NVIDIA GPUs are used for one model. Layers fill the one with the most free VRAM first, then the next, and the startup message lists which layers went where; a model that fits on the first GPU stays there. This adds up VRAM, it doesn't run the GPUs in parallel: a token goes through them one after the other, crossing once per GPU, so a GPU on a slow link such as Thunderbolt loses little. `SSD_LLM_CUDA_DEVICE` picks the GPUs and their order. Two limits: a Gemma 4 model split over GPUs runs its layers one round trip at a time, several times slower than on one GPU, and mixture-of-experts models only fill more VRAM with `SSD_LLM_HOT_EXPERTS` (layers are then spread in proportion to free VRAM, and each GPU keeps its own layers' experts). Tested by treating one GPU as two (`SSD_LLM_CUDA_DEVICE=0,0`), not yet on two physical GPUs.
- **Whole tokens on the GPU:** for a dense Llama-style model, each generated token runs through all of its GPU layers in one go, including RMSNorm, RoPE and attention over a VRAM copy of those layers' KV cache, with one copy to the GPU and one back per token; then it continues through the CPU layers. The KV copy grows as the context does and needs `n_gpu_layers × 2 × kv_dim × 4` bytes per token (256 KB for all of Mistral 7B); if it doesn't fit, the GPU layers run one at a time with attention on the CPU.
- **Prompts through CPU layers:** a batch of 32 tokens or more (a prompt) runs the projections and dense feed-forwards of the layers kept on the CPU on the GPU anyway, copying their weights over for that call, as llama.cpp does: the GPU computes a large batch so much faster that it more than pays for the copy. The GPU split keeps room in VRAM for it (one layer's feed-forward and its activations), which can leave a layer or two fewer on the GPU. Qwen3-Next-path models only (Qwen3.5, Qwen3-Next, GLM, DeepSeek, Muse Glimmer…); the routed experts of mixture-of-experts models stay on the CPU. `SSD_LLM_GPU_BATCH` changes the threshold.
- **Tensor cores for prompts:** on GPUs of compute capability 8.0 and later, quantized matrices multiply 64 tokens or more with int8 `mma.sync` kernels, 64 rows × 64 tokens per block, so each weight is read once per 64 tokens. Fewer tokens, such as draft checks, keep the `dp4a` kernels, whose numbers for a token don't depend on how many tokens are in the call.
- At startup, `ssd-llm` prints `✓ CUDA GPU acceleration active: <GPU> …`, or the reason it fell back to the CPU.

| Environment variable | Effect |
|---|---|
| `SSD_LLM_NO_CUDA=1` | Turn the CUDA backend off |
| `SSD_LLM_CUDA_DEVICE=N[,N…]` | Use these GPUs, in this order, e.g. `1` or `1,0` (default: all, most free VRAM first) |
| `SSD_LLM_CUDA_VRAM_MB=N[,N…]` | Limit each GPU's weight cache to N MiB, or give one number per GPU in the order above (default: free VRAM minus 1 GiB) |
| `SSD_LLM_GPU_LAYERS=N` | Run at most the first N layers on the GPU (`--gpu-layers` overrides it) |
| `SSD_LLM_TENSOR_CORES=0` | Don't use the tensor-core kernels (GPUs of compute capability 8.0 and later) for prompts: neither the matrix products of 64 tokens or more nor attention |
| `SSD_LLM_TC_ATTENTION=0` | Compute a prompt's attention with the float kernels instead of on the tensor cores, keeping them for the matrix products |
| `SSD_LLM_GPU_BATCH=N` | Batches of at least N tokens (default 32) run the CPU layers' projections on the GPU, copying their weights per call; `0` turns this off |
| `SSD_LLM_HOT_EXPERTS=auto\|N` | Qwen3-Next MoE models: keep up to N often-used experts per layer in VRAM (`auto`: as many as fit). Off by default and with `0`; see below |

### Qwen3-Next models (Qwen3-Coder-Next)

`run`, `chat` and `serve` support the `qwen3next` architecture, such as [Qwen3-Coder-Next](https://huggingface.co/Qwen/Qwen3-Coder-Next-GGUF). These models are split across several GGUF files: download all of them into one folder and pass the first one. The others are found by name.

```bash
ssd-llm run models/Qwen3-Coder-Next-Q4_K_M-00001-of-00004.gguf \
  --prompt "Write a Python function that checks if a number is prime." --temperature 0
ssd-llm chat models/Qwen3-Coder-Next-Q4_K_M-00001-of-00004.gguf
```

- The prompt is wrapped in the ChatML template unless it already contains `<|im_start|>`. `chat` keeps the conversation state between turns, so earlier turns are not reprocessed.
- The model is 80B parameters with 3B active per token (512 experts, 10 used per token). Only the experts a token selects are read, straight from the memory-mapped files. Run it from an SSD, and with enough RAM for the OS to keep the files cached (about 48 GB for Q4_K_M) if you want speed after the first few tokens.
- With the CUDA backend, the attention and DeltaNet projections, dense feed-forwards and the output head run on the GPU when their weights are Q4_0, Q8_0, Q4_K, Q5_K or Q6_K; so does the shared expert of each MoE layer on the GPU. The routed experts and the recurrent state updates stay on the CPU, and so does attention, except a prompt's: from 32 tokens it runs on the GPU for every layer, heads of 64, 128 or 256. With `SSD_LLM_HOT_EXPERTS=auto`, the experts the router picks most often are kept in VRAM and computed on the GPU while the CPU computes the others; it is off by default because on an 8 GB GPU with a 16-thread CPU it doesn't change the speed. Layers get the GPU in order, as many as fit in VRAM or the `--gpu-layers` limit allows, and the split is printed when the model loads. Q4_K and Q6_K weights use AVX2 kernels on the CPU when it has AVX2 and FMA. `--memory-budget` and the layer cache don't apply.
- `serve` answers `/api/generate`, `/api/chat` and `/v1/chat/completions` with the ChatML template. It keeps the model state after recent prompts and replies (up to 2 GiB), so when a chat client resends the conversation with a new message, only the new part is processed. The recurrent layers can't be rewound, so this works when the earlier messages are unchanged; editing an older message processes the conversation again. Requests that run the model take turns; the others (`/api/tags`, `/api/ps`, `/health`, ...) are answered right away.
- Not supported yet for this architecture: embeddings, speculative decoding, LoRA and grammars.

#### Qwen3.8-Flash-Next (`qwen4exp`, experimental)

The same commands run the `qwen4exp` architecture, a preview of the next Qwen design, such as [ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF). It keeps Qwen3-Next's layers and adds:

- four parallel copies of the hidden state ("hyper-connections"), blended by learned gates before each block and updated with per-copy weights after it;
- an n-gram embedding table on one layer: the last 2–3 tokens are hashed into rows of a large table, which is the whole second GGUF file (28.8 GB for the IQ1_M release). Only 16 short rows are read per token, so the file can stay on the SSD;
- sparse attention ("QSA") on the full-attention layers: beyond 2048 tokens of context, each token attends to 2048 earlier tokens picked by a small indexer (the best blocks of 4 consecutive tokens), plus the last few tokens of its own block. Up to 2048 tokens it is ordinary attention. The KV cache still keeps every token, so memory grows with the context as usual.

The model is still experimental: its multi-token prediction head and image input are not used.

#### Qwen3.5 (`qwen35`, `qwen35moe`)

Qwen3.5 uses the same hybrid layers. The dense models (`qwen35`, e.g. Qwen3.5 9B) have one ordinary feed-forward per layer instead of experts; the MoE models (`qwen35moe`) have experts like Qwen3-Next. They run with the same commands, including by Ollama name:

```bash
ssd-llm run qwen3.5:9b --prompt "Write a Rust function that reverses a string." --temperature 0
ssd-llm serve qwen3.5:9b --port 8080
```

- Qwen3.5 thinks before answering: replies start with a `<think>` block, which can use up a small `--max-tokens`.
- Image input is not supported; Ollama's vision projector file is ignored.
- Multi-token prediction layers, if a file has them, are skipped.
- Qwen3.5 9B Q4_K_M fits in 8 GB of VRAM: on an RTX 5070 Laptop it prefills at about 38 tok/s and generates at 16–23 tok/s (5 tok/s on the CPU alone).

### Gemma 4 (`gemma4`)

`run`, `chat` and `serve` run the dense Gemma 4 models (E2B, E4B, 12B, 31B), including by Ollama name. The prompt is wrapped in Gemma 4's turn template (`<|turn>user … <turn|>`) unless it already contains `<|turn>`, and `<bos>` is added when it's missing.

```bash
ssd-llm run nemotron-3.5-bolt:e4b --prompt "Explain mutexes in two sentences." --temperature 0
```

- Supported: sliding-window and full-attention layers with their own head sizes and RoPE settings, layers that share earlier layers' keys and values, per-layer embeddings, and the logit soft-cap. Follows llama.cpp's `src/models/gemma4.cpp`.
- Not supported yet: the mixture-of-experts model (26B A4B), image and audio input, thinking mode (`<|think|>` is not added), tools, embeddings.
- Checked against Ollama at temperature 0 on an E4B model (Nemotron 3.5 Bolt E4B, Q4_K_M): prompts tokenize identically, and the outputs match token for token except where the two best tokens are nearly tied in both engines.
- When the whole model fits in VRAM, each generated token goes through every layer on the GPU in one upload, one replayed CUDA graph and one download. Speed on an RTX 5070 Laptop, E4B Q4_K_M, in the reduced power state the GPU settles into under sustained load: 40–48 tok/s generation (49 tok/s after a 1173-token prompt), against 70–96 tok/s for Ollama measured the same way; prefill 30–50 tok/s, depending on the GPU's clocks. On the CPU alone, generation runs at about 7 tok/s.

### GLM-4 (`glm4`)

`run`, `chat` and `serve` run GLM-4 models such as GLM-4-9B-0414 and GLM-4-32B-0414, including by Ollama name. The prompt is wrapped in GLM-4's template (`[gMASK]<sop><|user|>\n…<|assistant|>\n`) unless it already contains `<|user|>`, and `[gMASK]<sop>` is added when it's missing.

```bash
ollama pull hf.co/bartowski/THUDM_GLM-4-9B-0414-GGUF:Q4_K_M
ssd-llm run hf.co/bartowski/THUDM_GLM-4-9B-0414-GGUF:Q4_K_M --prompt "Explain mutexes in two sentences." --temperature 0
```

- Supported: the post-attention and post-feed-forward norms, query/key/value biases (separate or fused `attn_qkv`), the stacked gate/up `ffn_up`, and RoPE on the first `rope.dimension_count` dimensions of each head. The tokenizer handles the `glm4` and `chatglm-bpe` pre-tokenizers. Follows llama.cpp's `src/models/glm4.cpp`.
- Not supported: GLM-4V (image input, M-RoPE), the older `chatglm` architecture (Ollama's own `glm4` model), tools. The mixture-of-experts GLM-4.5 family is covered below.
- Checked against Ollama at temperature 0 on GLM-4-9B-0414 Q4_K_M: the same 26 prompt tokens, and the same 200-token reply except for one padding space in a table.
- Speed on an RTX 5070 Laptop, GLM-4-9B-0414 Q4_K_M with every layer on the GPU: 16 tok/s generation and about 40 tok/s prefill, against 23 tok/s generation for Ollama. Generation still makes a few GPU round trips per layer; it doesn't use Gemma 4's whole-token CUDA graph yet.

### GLM-4.5 (`glm4moe`)

`run`, `chat` and `serve` run GLM-4.5's mixture-of-experts models, such as GLM-4.5-Air, with the same prompt template. For a model split over several files, give the first one:

```bash
ssd-llm run GLM-4.5-Air-Q4_K_M-00001-of-00002.gguf --prompt "Write a palindrome check in Rust." --temperature 0
```

- Supported: dense leading layers, sigmoid routing with the `exp_probs_b` selection bias, the shared expert, and optional query/key norms. Multi-token-prediction layers are skipped. Follows llama.cpp's `src/models/glm4-moe.cpp`.
- Not supported: GLM-4.5V (image input), tools. The model's `<think>` section is printed as part of the reply.
- Tested with GLM-4.5-Air Q4_K_M (73 GB): coherent, repeatable replies and a two-turn chat. The output has not been compared with another engine.
- Speed on an RTX 5070 Laptop with 96 GB of RAM: 5–6 tok/s generation and about 3.5 tok/s prefill on a short prompt once the file is cached in RAM; 1.7 tok/s on the first run, while it is read from the SSD. Some later runs were as slow as that first one. The experts run on the CPU, and attention, the shared experts and the output head on the GPU.

### DeepSeek-V2 and GLM-4.7-Flash (`deepseek2`)

`run`, `chat` and `serve` run models with DeepSeek-V2's latent attention and mixture of experts: DeepSeek-V2-Lite and DeepSeek-Coder-V2-Lite, and GLM-4.7-Flash, which uses the same architecture. The prompt template is chosen from the one in the file.

```bash
ssd-llm run GLM-4.7-Flash-Q4_K_M.gguf --prompt "Write a palindrome check in Rust." --temperature 0 --max-tokens 1000
```

- Supported: direct or low-rank queries, key/value projections split per head or fused (`attn_kv_b`), YaRN context scaling, softmax and sigmoid routing. The cache keeps the latents, not every head's keys and values: for GLM-4.7-Flash, 576 values per token and layer instead of 10240. Follows llama.cpp's `src/models/deepseek2.cpp`.
- Not supported: DeepSeek-V3 and R1 (their pre-tokenizer is missing), grouped expert routing, tools.
- GLM-4.7-Flash thinks before it answers: replies start with a `<think>` block, which can use up a small `--max-tokens`. `chat` applies no repetition penalty to it by default, because a penalty turns its thinking into nonsense; avoid setting one in `serve` requests too.
- Checked against Ollama on Q4_K_M files of DeepSeek-Coder-V2-Lite and GLM-4.7-Flash by scoring Ollama's temperature-0 replies to six prompts (up to 2349 tokens) token by token: the same prompt token counts, and the same most likely token for 98–99% of them. The rest are near ties, except one token where Ollama's own CPU and GPU results disagree.
- Speed on an RTX 5070 Laptop with an i9-14900HX, after a prompt of about 600–700 tokens. With the CPU held at its 2.2 GHz base clock: DeepSeek-Coder-V2-Lite 5.5 tok/s generation and 17 tok/s prefill, GLM-4.7-Flash 3.3 and 10 tok/s. With the CPU boosting, DeepSeek-Coder-V2-Lite reached 11–12 and 45 tok/s (20 tok/s generation after a short prompt, against about 40 for Ollama). The experts run on the CPU, so its clock decides the speed.

### Muse Glimmer (`muse-glimmer`)

`run`, `chat` and `serve` run Meta's Muse Glimmer 1.5 (text only), e.g. the `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` file from `meta-models/Muse-Glimmer-1.5-30B-GGUF`. Prompts are written as the model's own template writes them without tools: a system turn with its knowledge cutoff, today's date, reasoning strength 512 (the template's default) and the recipients its messages may have, then `<|start|>user<|message|>…<|eot|><|start|>assistant`. A prompt that already contains `<|start|>` is used as it is.

```bash
ssd-llm run Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --prompt "Write a Python function that reverses a string." --temperature 0 --max-tokens 1000
```

- Supported: the normed embeddings, pre- and post-norms around attention and the feed-forward, per-head query/key norms, three sliding-window layers (window 2048, RoPE) to one full layer (no RoPE), the sigmoid gate on the attention output, the logit scale and soft cap, and the `inkling2` tokenizer (GPT-4o's split, words that are tokens taken whole; prompts start with `<bos>` as in llama.cpp). Follows llama.cpp's `src/models/muse-glimmer.cpp`.
- The model thinks in a message to itself before it answers: a reply looks like ` to=self<|message|>…<|eom|><|start|>assistant to=user<|message|>answer`, and the headers are printed as they are. A reply ends at `<|eot|>`. In a chat, earlier replies keep only their answer.
- Not supported: image and video input, tools, the DFlash draft model.
- Checked against llama.cpp b13550 on Muse Glimmer 1.5 Q4_K: the same token ids for 10 sample texts (code, numbers, several scripts, special tokens). At temperature 0, one of three replies follows llama.cpp's as far as it did on the CPU; the other two part after 175 and 94 characters, at other wordings of the model's reasoning that look like near-ties. On the CPU they parted after 230 and 269 characters, where the two best tokens were nearly tied (47.6% against 45.5%, and 28.3% against 26.0%). The GPU sums the norms in another order, so an int8 input now and then rounds the other way.
- Speed on an RTX 5070 Laptop (8 GB) with an i9-14900HX and 96 GB of RAM, against llama.cpp b13550 in alternating runs on the same machine. `SSD_LLM_CUDA_VRAM_MB=4500` keeps Windows from paging VRAM out when other programs use the GPU. With it, 15 of 52 layers stay on the GPU (20 without it); it changes speed very little.

  | | ssd-llm | llama.cpp |
  |---|---|---|
  | Prefill, 1413-token prompt | 199–236 tok/s | 209–253 tok/s |
  | Prefill, 4967-token prompt | 247–258 tok/s | 260–269 tok/s |
  | Generation after the 1413-token prompt | 3.3–3.7 tok/s | 2.9–4.0 tok/s |
  | Generation after the 4967-token prompt | 2.8–3.3 tok/s | 3.7–3.9 tok/s |

  Generation is limited by RAM bandwidth: the CPU layers' weights are read once per token, so 8 threads are as fast as 16. The generation figures were measured before split-position attention (see the changelog), which made generation after the 4967-token prompt 14% faster in a later A/B.

## Quick Start

```bash

# Download a model from Hugging Face
ssd-llm pull TheBloke/Llama-2-7B-GGUF:llama-2-7b.Q4_0.gguf

# List local models (subfolders and Ollama's models too), with their architecture
ssd-llm models

# Use a model Ollama has already downloaded, by its Ollama name
ssd-llm run qwen3.5:9b --prompt "Hello"

# Show model info
ssd-llm info model.gguf

# Run inference with 8GB memory budget
ssd-llm run model.gguf --memory-budget 8G --prompt "Explain quantum computing"

# Benchmark SSD streaming performance
ssd-llm bench model.gguf --memory-budget 8G

# Evaluate perplexity (measure quantization quality)
ssd-llm perplexity model.gguf wiki.txt --memory-budget 8G
ssd-llm perplexity model.gguf wiki.txt --context-size 512 --stride 256 --verbose
ssd-llm perplexity model.gguf wiki.txt --json  # CI/CD integration

# Start Ollama-compatible API server
ssd-llm serve model.gguf --memory-budget 8G --port 11434

# Speculative decoding with draft model (2-3x faster)
ssd-llm run model-70b.gguf --draft-model model-1b.gguf --prompt "Hello" --draft-ahead 3

# Adaptive draft length (auto-tunes K based on acceptance rate)
ssd-llm run model-70b.gguf --draft-model model-1b.gguf --prompt "Hello" --adaptive-draft

# Serve with speculative decoding
ssd-llm serve model-70b.gguf --draft-model model-1b.gguf --memory-budget 8G

# Enable prompt prefix caching (reuse KV states across requests)
ssd-llm run model.gguf --prompt "Hello" --prompt-cache

# Tensor parallelism (auto-detected or manual)
ssd-llm run model-70b.gguf --prompt "Hello" --tensor-parallel 4

# Server with prompt caching
ssd-llm serve model.gguf --memory-budget 8G --prompt-cache

# PagedAttention with INT8-quantized SSD swapping (4x less I/O)
ssd-llm serve model.gguf --memory-budget 8G --paged-kv --swap-quantize

# Sliding window attention (bounded memory for long contexts)
ssd-llm run model.gguf --prompt "Hello" --sliding-window 4096 --sink-tokens 4

# Memory-mapped KV cache (ultra-long contexts, spills to SSD)
ssd-llm run model.gguf --prompt "Hello" --mmap-kv --max-tokens 32768

# GQA is auto-detected — just run and see the optimization message
ssd-llm run llama-70b.gguf --prompt "Hello" --memory-budget 16G

# Generate default config file
ssd-llm config --init

# Run micro-benchmarks
cargo bench
```

## LoRA Adapters

Load fine-tuned LoRA adapters at inference time without modifying the base model:

```bash
# Run with a single LoRA adapter
ssd-llm run model.gguf --prompt "Hello" --lora adapter.gguf

# Multiple adapters with custom scaling
ssd-llm run model.gguf --prompt "Hello" --lora adapter1.gguf --lora adapter2.gguf --lora-scale 0.8

# Chat with LoRA adapter
ssd-llm chat model.gguf --lora adapter.gguf

# Serve with LoRA adapter
ssd-llm serve model.gguf --lora adapter.gguf
```

LoRA adapters are loaded from GGUF files containing `*.lora_a` / `*.lora_b` tensor pairs. The adapter weights are merged into the base model weights at layer-load time using the formula: `W' = W + (alpha/r) * scale * B @ A`. Rank and alpha are auto-detected from GGUF metadata.

### Grammar-Constrained Generation

Use GBNF grammars (llama.cpp-compatible) to constrain output to any structured format:

```bash
# Inline grammar
ssd-llm run model.gguf --prompt "Generate a color:" --grammar 'root ::= "red" | "green" | "blue"'

# Grammar from file
ssd-llm run model.gguf --prompt "Write SQL:" --grammar-file sql.gbnf

# Via API (Ollama endpoint)
curl -s http://localhost:11434/api/chat -d '{
  "model": "llama3",
  "messages": [{"role": "user", "content": "List 3 colors as JSON"}],
  "grammar": "root ::= \"[\" ws item (\",\" ws item)* ws \"]\"\nitem ::= \"\\\"\" [a-z]+ \"\\\"\"\nws ::= [ ]*"
}'
```

GBNF grammars support: literals, character classes (`[a-z]`, `[^0-9]`), rule references, groups, quantifiers (`?`, `*`, `+`), and alternatives (`|`). The grammar engine filters token logits at each generation step, ensuring output always matches the defined grammar.

## API Server

The `serve` command starts an Ollama-compatible HTTP server:

```bash
ssd-llm serve model.gguf --memory-budget 8G
```

### Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/api/generate` | POST | Text generation (Ollama format) |
| `/api/chat` | POST | Chat completion (Ollama format) |
| `/api/tags` | GET | List loaded models |
| `/api/version` | GET | Server version |
| `/v1/chat/completions` | POST | OpenAI-compatible chat |
| `/health` | GET | Readiness probe (JSON) |
| `/metrics` | GET | Prometheus-compatible metrics |

### Usage with curl

```bash
# Ollama-style generation
curl -X POST http://localhost:11434/api/generate \
  -d '{"prompt": "What is Rust?", "num_predict": 128}'

# OpenAI-compatible chat
curl -X POST http://localhost:11434/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "Hello!"}], "max_tokens": 128}'
```

### Postman collection

[`postman/ssd-llm.postman_collection.json`](postman/ssd-llm.postman_collection.json) has a request for each endpoint, with tests: status, Ollama-style generate and chat (streaming, raw prompts, follow-up turns), OpenAI-style chat completions and embeddings, and pulling models. Import it into Postman and set the `baseUrl` (default `http://127.0.0.1:8080`) and `model` collection variables. The Postman CLI runs it too:

```bash
postman collection run postman/ssd-llm.postman_collection.json --env-var "baseUrl=http://127.0.0.1:8080" -i "Ollama API" -i "OpenAI API"
```

## How It Works

### Layer Streaming Architecture

Traditional LLM inference loads the entire model into RAM. **ssd-llm** takes a different approach:

1. **GGUF Parser** reads model metadata and tensor offsets without loading data
2. **mmap Loader** memory-maps the model file — the OS handles page faults. Dense Llama-style layers are computed straight from their quantized weights in the mapped file, so RAM use stays near the file size (Mistral 7B Q4_K_M: about 4.5 GB, mostly the OS file cache, instead of about 29 GB of decoded f32 weights). MoE models, LoRA adapters and Metal still decode layers to f32 into the layer cache that `--memory-budget` sizes.
3. **Predictive Prefetcher** issues `madvise(MADV_WILLNEED)` for the next layer while the current one computes
4. **LRU Cache** keeps hot layers (embeddings, output weights) pinned in memory
5. **Eviction** calls `madvise(MADV_DONTNEED)` on completed layers to free page cache

### Why Apple Silicon?

Apple's Unified Memory Architecture is uniquely suited for this:

| Feature | Apple Silicon | Traditional PC |
|---|---|---|
| Memory | Unified (CPU+GPU shared) | Separate RAM + VRAM |
| SSD Speed | 5-7 GB/s (M3/M4 Pro) | 3-5 GB/s (NVMe) |
| Memory Bandwidth | 200-800 GB/s | 50-100 GB/s (DDR5) |
| GPU Access | Direct to unified memory | PCIe copy required |

The fast SSD + unified memory means layer streaming has very low overhead on Mac.

## Benchmarks

> v0.5 — Speculative decoding with draft model, KV cache rollback

| Model | Quant | Size | Memory Budget | Layer Load | Est. tok/s |
|---|---|---|---|---|---|
| LLaMA 7B | Q4_0 | 3.5 GB | 4 GB | ~2ms/layer | TBD |
| LLaMA 13B | Q4_0 | 7 GB | 8 GB | ~4ms/layer | TBD |
| LLaMA 70B | Q4_0 | 35 GB | 8 GB | ~8ms/layer | TBD |

Run `ssd-llm bench` on your machine to get actual numbers.

## Comparison

| Feature | ssd-llm | llama.cpp | Ollama |
|---|---|---|---|
| SSD Streaming | ✅ Intelligent | ⚠️ Naive mmap | ❌ Full RAM |
| Predictive Prefetch | ✅ madvise hints | ❌ | ❌ |
| Memory Budget | ✅ Configurable | ❌ | ❌ |
| Layer-level Cache | ✅ LRU + pinning | ❌ | ❌ |
| Speculative Decoding | ✅ Draft model | ✅ (v0.6+) | ❌ |
| Continuous Batching | ✅ Layer-major | ✅ | ✅ |
| Prompt Caching | ✅ Prefix matching | ❌ | ❌ |
| Tensor Parallelism | ✅ Multi-thread | ✅ | ✅ (via llama.cpp) |
| Metal GPU | ✅ Shaders + SIMD | ✅ | ✅ (via llama.cpp) |
| GGUF Support | ✅ | ✅ | ✅ |
| Quantization | Q4_0, Q8_0, F16 | All | All |
| API Server | ✅ Ollama + OpenAI | ✅ | ✅ |

## Architecture

```
src/
  main.rs              — CLI + entry point
  model/
    gguf.rs            — GGUF v2/v3 parser
    loader.rs          — mmap-based lazy loader
    cache.rs           — LRU layer cache with memory budget
  inference/
    transformer.rs     — Layer-by-layer forward pass
    attention.rs       — Multi-Head Attention with KV cache (GQA support)
    kv_cache.rs        — Key-Value cache for autoregressive generation
    feed_forward.rs    — SwiGLU FFN
    sampler.rs         — Temperature, Top-K, Top-P sampling (xorshift64)
    speculative.rs     — Speculative decoding engine (draft + verify)
    tokenizer.rs       — BPE tokenizer with SentencePiece support
    prompt_cache.rs    — Prompt prefix KV state caching
    tensor_parallel.rs — Multi-threaded tensor parallelism
    grammar.rs         — GBNF grammar parser + constrained generation engine
  metal/
    compute.rs         — Metal compute + SIMD-optimized ops (auto GPU dispatch)
    gpu.rs             — metal-rs GPU pipeline (real Metal compute)
    shaders/           — .metal compute shaders (matmul, rmsnorm, rope, softmax)
  ssd/
    streamer.rs        — SSD → RAM streaming engine
    prefetch.rs        — Predictive prefetcher
    mmap_pool.rs       — mmap pool with madvise management
  api/
    server.rs          — Ollama-compatible HTTP API server (graceful shutdown, CORS)
    openai.rs          — OpenAI-compatible types + ChatML formatting
    metrics.rs         — Health & Prometheus metrics
  pull/
    mod.rs             — HuggingFace model downloader with resume support
  config.rs            — TOML configuration file support
  benchmark.rs         — Performance measurement
benches/
  inference_bench.rs   — Criterion micro-benchmarks (softmax, matvec, RoPE, SiLU)
```

## Speculative Decoding

Speculative decoding uses a small "draft" model (e.g. 1B parameters) to propose candidate tokens, then verifies them with the large target model. This is particularly effective for ssd-llm because:

1. **Draft model fits in RAM** — no SSD streaming needed for the small model
2. **Target model streams fewer times** — accepted draft tokens skip expensive SSD I/O
3. **Mathematically lossless** — the output distribution is identical to the target model

### How it works

```
Draft Model (1B, in RAM):    [tok1] → [tok2] → [tok3] → [tok4] → [tok5]
                                ↓        ↓        ↓        ↓        ↓
Target Model (70B, SSD):    verify   verify   verify   REJECT   resample
                                ✓        ✓        ✓        ✗        →tok4'
```

With a good draft model, 60-80% of tokens are accepted, meaning the target model does ~40% fewer forward passes. For SSD-streaming workloads this translates to 2-3x speedup.

### Configuration

- `--draft-model <path>` — Path to the draft GGUF model (same tokenizer family)
- `--draft-ahead <K>` — Number of tokens to draft per round (default: 3, try 2-8)

Higher `draft-ahead` values give more potential speedup but waste more compute on rejections. Start with 3 and tune based on your model pair's acceptance rate.

Speculative decoding samples with the temperature, top-k and top-p it is given. At temperature 0 with CUDA it produces exactly the text the model produces alone: the GPU computes a token with the same numbers whether it is decoded alone or checked in a batch of drafts. `serve` uses the draft model for Llama-family models when a request asks for nothing more; requests with penalties, a grammar, Mirostat, min-p, tail-free sampling or a seed use the model alone.

## Prior Art & Research

This project builds on insights from:

- **llama.cpp** — Uses mmap but with no intelligent page management
- **FlexGen** — SSD offloading for throughput-oriented inference
- **PowerInfer** — Sparsity-based selective loading
- **LLM in a Flash** (Apple Research) — Flash memory optimization for LLM inference
- **FlexInfer** — Flexible offloading with computation-I/O overlap

## Roadmap

- [x] v0.1 — GGUF parser, mmap loader, LRU cache, prefetcher, CPU inference
- [x] v0.2 — Metal compute foundation, SIMD ops, Ollama + OpenAI API server
- [x] v0.3 — KV cache, Metal shader compilation, SwiGLU FFN, quantized GPU kernels (Q4_0/Q8_0)
- [x] v0.4 — Full Metal GPU dispatch via metal-rs, BPE tokenizer, streaming responses
- [x] v0.5 — Speculative decoding with draft model, KV cache rollback
- [x] v0.6 — Batch prefill optimization, adaptive draft length
- [x] v0.7 — Continuous batching, prompt caching, tensor parallelism
- [x] v0.8 — Sliding window attention, GQA optimization, memory-mapped KV cache
- [x] v0.9 — Structured benchmark suite, flash attention, health/metrics API
- [x] v1.0 — Production-ready: model downloader, config files, graceful shutdown, criterion benchmarks, CORS, clippy-clean
- [x] v1.1 — OpenAI embeddings API (`/v1/embeddings`), models listing (`/v1/models`), L2-normalized embedding extraction
- [x] v1.2 — Chat templates (Llama 2/3, Mistral, Gemma, Phi-3, ChatML), stop sequences, repetition/frequency/presence penalties, proper token usage tracking
- [x] v1.3 — K-quant GPU dequantization (Q4_K, Q6_K Metal shaders), unified quantized matvec dispatch
- [x] v1.4 — INT8 KV cache quantization for 4x memory reduction
- [x] v1.5 — RoPE scaling (Linear, NTK-aware, YaRN) + Min-P sampling
- [x] v1.6 — Tail-Free Sampling (TFS) + Mirostat v1/v2 adaptive sampling
- [x] v1.7 — Interactive chat CLI + JSON mode for structured output
- [x] v1.8 — LoRA adapter support (load fine-tuned adapters from GGUF)
- [x] v1.9 — Function calling / Tool use (OpenAI-compatible, multi-turn, parallel calls)
- [x] v1.10 — Mixture of Experts (MoE) — sparse expert routing for Mixtral-style models
- [x] v1.11 — GBNF grammar-constrained generation for arbitrary structured output
- [x] v1.12 — Vision/Multimodal support (CLIP ViT encoder for LLaVA-style image understanding)
- [x] v1.13 — Ollama model management API (/api/show, /api/pull, /api/copy, /api/delete, /api/ps)
- [x] v1.14 — Q3_K + Q5_K GPU dequantization, Ollama /api/embed endpoint
- [x] v1.15 — Q2_K/Q8_K GPU dequantization — complete K-quant family on Metal
- [x] v1.16 — PagedAttention — vLLM-style paged KV cache management
- [x] v1.17 — SSD Block Swapping — automatic KV cache page swapping to SSD
- [x] v1.18 — Quantized Block Swapping — INT8 compression for 4x less SSD I/O
- [x] v1.35 — GPU-Accelerated Forward Pass — fused Metal kernels (QKV+RoPE, SwiGLU) wired into main inference loop, 9× fewer GPU dispatches per token
- [x] v1.28 — Metal Flash Attention — fused GPU attention kernel (QK scoring + online softmax + V accumulation in single dispatch)
- [x] v1.27 — ARM NEON SIMD — explicit NEON intrinsics for 2-4x CPU matvec/rmsnorm/softmax speedup

## Requirements

- macOS 13+ (Apple Silicon recommended)
- Rust 1.75+
- GGUF model file (from [HuggingFace](https://huggingface.co/models?library=gguf))

## License

MIT

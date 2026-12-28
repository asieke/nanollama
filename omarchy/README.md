# nanollama (Omarchy Linux x86_64 AVX-512 VNNI Edition)

Standalone Omarchy-optimized Rust inference engine under `omarchy/` — leaves the root macOS / Apple Silicon `nanollama` crate completely untouched.

### Highlights (10 Measured Optimization Loops on Ryzen 9 7940HS)
- **Native Linux CPU `qwen4exp` engine (`src/qwen4_cpu.rs`):** 4-stream Hyper-Connections, NVMe-streamed 20B PLE n-gram table (`MADV_RANDOM` + parallel 16-head gather, `< 0.8 ms/tok`), 30 Gated DeltaNet layers (AVX-512 register-resident row step), 10 QSA Attention layers, 256-expert MoE + shared expert, and rank-2 PEFT LoRA (`--lora`) support.
- **Zen 4 AVX-512 VNNI SIMD (`src/simd.rs`):** 512-bit ZMM N-token (`NT=2..5`) batched GEMM and 4-row matvec kernels for `Q4_K`, `Q5_K`, `Q6_K`, `Q4_0`, `Q8_0`, `BF16`, `F16`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`.
- **Native CPU MTP Speculative Decoding:** supports inline `blk.40` (`nextn_predict_layers`) and sibling `mtp-*.gguf` sidecars with fast `Q4_0` draft head, single-pass batched trunk verification, and exact GDN/PLE rollback.
- **Measured throughput (`Qwen4-35B-A3B Q4_K_M` + `OpenUncensored` LoRA, 8 Zen 4 cores):**
  - Prefill (64t): `6.2 → 39.7–49.3 tok/s` (`6.4–8.0×`)
  - Decode (63t): `6.3 → 25.6 tok/s` (`4.06×`, `87.5%` MTP acceptance, `4.50 tok/step`, RSS `10.2 GB`)
- **Low-RAM `dondon-Q2_K_S` (12 GB active trunk, 88.1% GPQA):** `34.6 tok/s` prefill, `15.0 tok/s` steady decode (`NANOLLAMA_NO_MTP=1`, RSS `6.15 GB`) or up to `20.8 tok/s` with MTP.

### Build & Run (Omarchy / Linux)
```sh
cd omarchy
cargo build --release --locked
cargo test --locked

./target/release/nanollama serve \
  --model /home/asieke/models/qwen4-35b-a3b/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf \
  --lora /home/asieke/models/qwen4-35b-a3b/lora-openuncensored \
  --alias qwen4-uncensored --host 127.0.0.1 --port 11434 --ctx 8192
```

---

# Upstream nanollama README

Run local language models on Apple silicon from the command line or over HTTP.
The Rust engine has no external crate dependencies. It uses memory-mapped
weights, CPU SIMD kernels and Metal compute shaders. The server supports
OpenAI and Ollama request formats.

## Quick start

Build with a recent stable Rust toolchain and the Xcode Command Line Tools on macOS.

```sh
git clone https://github.com/asieke/nanollama.git
cd nanollama
cargo build --release --locked
cargo test --locked
export PATH="$PWD/target/release:$PATH"
nanollama --help
```

Supply a supported local GGUF checkpoint. Weights and adapters are separate downloads.

```sh
model="/path/to/model.gguf"
nanollama show "$model"
nanollama run "$model" "What is the capital of France?" --temp 0 --max-tokens 32
nanollama serve --model "$model" --alias local --host 127.0.0.1 --port 11434
```

With the server running, try a request from a second terminal.

```sh
curl -fsS http://127.0.0.1:11434/health
curl -fsS http://127.0.0.1:11434/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"local","messages":[{"role":"user","content":"What is 2 + 2?"}],"max_tokens":32,"temperature":0,"stream":false}'
```

Keep the server on loopback for local use. Run `nanollama bench "$model"`
to measure prefill, decode speed and memory use. The optional voice and
music commands require separate workspace components.

## Qwen4 LoRA on Apple silicon

```sh
base="/path/to/Qwen4-35B-A3B-Q4_K_M.gguf"
adapter="/path/to/adapter"
nanollama run "$base" "Write a limerick about a compiler." --lora "$adapter"
nanollama serve --model "$base" --lora "$adapter" --alias qwen4-lora
```

`--lora` accepts a PEFT directory or safetensors file next to `adapter_config.json`.
The user scale multiplies alpha divided by rank. It defaults to 1. A scale of 0 skips the adapter.
The server pins a single adapter to its preloaded model. Omit `--models-dir` in that mode.
The implementation supports rank 1–32, F32/F16/BF16 factors, and the Qwen4-35B-A3B text
trunk's linear attention output, attention output, shared expert down, and fused routed expert
down projections. Other layouts, split expert banks, DoRA and per-layer rank overrides are unsupported.

## Mistral 5 NemoChonk (Native MXFP4 Safetensors)

`nanollama` natively runs **Mistral 5 Nano Preview (`NemoChonk-Nano-95B-A7B-Preview`)** directly from its 4-shard Mistral safetensors directory with zero weight conversion or duplication (`mmap` + Metal 4 `MTLResidencySet`), built-in **Tekken v15 (`n4-v6`, 262K vocab)** tokenizer (`src/tekken.rs`), and Metal 4 / Metal 3 GPU kernels (`src/nemochonk_metal.rs`, `src/nemochonk.metal`, `src/nemochonk_m4.metal`) plus an exact FP32 CPU reference engine (`src/nemochonk.rs`).

Architecture support includes 3-stream wide residual connections, 32 Gated DeltaProduct (GDP) rank-3 Householder linear-attention layers, 8 DSA sparse NoPE MQA layers with 4-head Lightning Indexer + exact GPU radix top-2048 selection, 28 cross-shard MXFP4 (`E2M1` + `UE8M0`) shortcut latent MoE layers (512 experts, top-10) with BF16 shared experts, and clamped squared-ReLU FFNs.

```sh
model=models/NemoChonk.2026.Nano.95BA7B.MXFP4-MiSTRAL

# Inspect checkpoint architecture & state budget
nanollama show "$model"

# Single-shot or interactive chat with tunable reasoning effort (low, high, max, none)
nanollama run "$model" "Write a Python function to check if a number is prime." --reasoning-effort low

# Serve OpenAI & Ollama APIs (supports reasoning_effort, [THINK] reasoning_content, and [TOOL_CALLS]/[ARGS])
nanollama serve --model "$model" --ctx 8192 --port 11434

# Benchmark prefill, decode & RSS
nanollama bench "$model" --ctx 4096 --prompt-len 256 --gen-len 64
```

## Bidirectional Decision Models (System One)

`nanollama` natively runs non-causal bidirectional **System One** decision checkpoints such as **NVIDIA Nemotron 3.5 Decision 8B** (`mistral3`, `attention.causal = false`, YaRN RoPE, Tekken tokenizer) on Metal 4 (plus CPU fallback) with zero KV-cache allocation and control-token sanitization.

```sh
model=models/gguf/NVIDIA-Nemotron-3.5-Decision-8B/NVIDIA-Nemotron-3.5-Decision-8B-Q8_0.gguf

# Inspect decision metadata
nanollama show "$model"

# Quick CLI choice / noul / score evaluation (returns calibrated probabilities JSON)
nanollama run "$model" --decision \
  --state "Customer asks for a refund on duplicate charge #8821" \
  --question "Route this ticket" \
  --option billing="Billing & refunds" \
  --option tech="Technical support"

# Full multi-question JSON request (inline, @file, or - for stdin)
nanollama run "$model" --decision --decision-layout no --request @request.json

# Serve POST /v1/systemone (and alias POST /v1/decision)
nanollama serve --decision --decision-layout own --model "$model" --port 11434

# Benchmark decision latency & throughput
nanollama bench "$model" --decision --decision-layout no --prompt-len 256 --questions 3
```

`--decision-layout` selects between `own` (`state_sees_own_question`, accuracy default), `no` (`state_sees_no_questions`, packed single-pass throughput), and `all` (`state_sees_all_questions`).

## Neutrino-2 on Apple Silicon

For the Mac weights, `serve` launches Fermion's optional Metal backend in place of the Rust process. This mode serves local OpenAI-compatible requests only. It uses the isolated environment in this source directory. To recreate it, run `uv venv --python 3.12 .fermion` and `uv pip install --python .fermion/bin/python fermion-research==0.3.29`.

```sh
nanollama serve --model /path/to/Neutrino-2/neutrino-2-mac.weights --ctx 131072 --port 18993
```

The defaults use an FP16 cache and the adjacent v3 draft head. Use `--draft v4` or `--no-spec` to compare.

## Concurrent serving

By default, a single generation slot supports model hot swaps. Metal chat requests can reuse
an interior checkpoint when a long document is followed by a short variable question.
The checkpoint is 64 tokens before the turn boundary and requires 512 tokens beyond the
system prefix. Recurrent models require an exact token match. Dense models can also rewind
to an exact common prefix within their sliding-window limit.

For concurrent streams, start a fixed model server.

```bash
nanollama serve --model "$model" \
  --parallel 4 --ctx 16384 --port 18094
```

- `--parallel N` requests 1 to 32 slots. When N exceeds 1, omit `--models-dir`. A pinned
  `--lora` applies to all slots. While multiple slots are active the model stays fixed.
  Restart to change it. Load and unload endpoints and Ollama `keep_alive: 0` return 409.
- Every slot has independent KV, sampler, recurrent and worker state. Weights are shared.
  One immutable Metal snapshot can seed other slots by copying the matched cache into
  their private buffers. Snapshot size is limited by `NANOLLAMA_SESSION_CACHE_MB` (default
  1024 MiB). It also limits each slot's separate session cache. Larger prefixes remain
  eligible for same-slot reuse. Four slots at 128K on stock Qwen4 were tested with
  `NANOLLAMA_SESSION_CACHE_MB=4096`. Check available memory before raising this limit.
- At startup macOS memory pressure, physical RAM, GGUF bytes, cache and scratch estimates
  can reduce the slot count. This is a sizing estimate. Check `GET /health` for actual
  `slots`, `active`, `queued`, `generating` and the oldest `active_session`.
- Tag requests with `"session_id": "talk"`. A POST to `/v1/cancel` with
  `{"session_id":"talk"}` stops matching active streams. Omitting the ID, using `"*"`
  or sending `"preempt": true` cancels all active streams. Queued requests remain queued.
- `NANOLLAMA_CACHE_TRACE=1` prints prompt, evaluated and reused token counts on Metal.

## HTTP API Endpoints

- **Ollama API**: `GET /`, `GET /api/version`, `GET /api/tags`, `GET /api/ps`, `POST /api/show`, `POST /api/generate` (chunked NDJSON streaming + `keep_alive: 0` unload), `POST /api/chat`, `POST /api/embed`, `POST /api/embeddings`
- **OpenAI API**: `GET /v1/models`, `POST /v1/chat/completions` (SSE & JSON), `POST /v1/completions` (SSE & JSON), `POST /v1/embeddings`
- **Observability**: `GET /health`, `GET /metrics` (Prometheus text format)
- **Control**: `POST /v1/cancel` (alias `/api/cancel`)

### Muse Glimmer 1.5 and Gemma 4 26B image input on Apple Silicon

The OpenAI chat endpoint accepts one inline PNG or JPEG in a user message.
Use a content array with an `image_url` part whose `image_url.url` is a base64
data URL, plus a `text` part. Remote URLs, multiple images, unsupported models,
invalid data and incompatible projectors return errors. Both models require Metal. Place the matching
projector beside the model or set `NANOLLAMA_MMPROJ` to its path.

| Model | Projector filename | Max image tokens | Health flag |
| --- | --- | ---: | --- |
| Muse Glimmer 1.5 30B INT4 | `mmproj-Muse-Glimmer-1.5-30B-INT4.gguf` | 256 | `glimmer_vision` |
| Gemma 4 26B | `mmproj-F16.gguf` | 140 | `gemma4_vision` |

The flags in `/health` indicate compiled support. The server opens the projector
only for image requests. Glimmer resizes to a grid of up to 448 × 448 pixels
to keep the encoder within one attention window. Small text may lose detail.
Both encoders use macOS ImageIO, CoreGraphics and Accelerate. Image turns
bypass text-prefix caching. Responses report `usage.image_tokens`, including
streaming requests with `stream_options.include_usage` enabled.

To check grounding with synthetic, unlabeled PNGs, run
`python3 tests/vision.py PORT` against that model on localhost.

## Acknowledgments

See [third-party notices](THIRD_PARTY_NOTICES.txt) for the ggml quantization tables.

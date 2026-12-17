<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/brand/arcangel-banner-dark.png">
    <img src="docs/brand/arcangel-banner-light.png" alt="ArcAngel, an open-source project by Enpora" width="860">
  </picture>
</p>

<h3 align="center">Fast local AI for Intel Arc A580 (Xe-HPG).</h3>
<p align="center">An Arc A580-focused fork of <a href="https://github.com/itstxl/arcangel">itstxl/arcangel</a> — tuned for 8 GB Alchemist GPUs running Qwen4-35B-A3B, with a built-in Web Chat UI.</p>

<p align="center">
  <a href="a580.md"><b>A580 Report</b></a> ·
  <a href="#install"><b>Install</b></a> ·
  <a href="#models">Models</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#documentation">Docs</a>
</p>

<p align="center">
  <a href="https://github.com/LeptonWu/arcangel/tags"><img alt="tag" src="https://img.shields.io/github/v/tag/LeptonWu/arcangel?sort=semver&label=version&labelColor=08080c&color=e2d9cb"></a>
  <a href="LICENSE"><img alt="license" src="https://img.shields.io/github/license/itstxl/arcangel?labelColor=08080c&color=e2d9cb"></a>
  <a href="docs/docker.md"><img alt="docker" src="https://img.shields.io/badge/docker-ghcr.io-e2d9cb?labelColor=08080c"></a>
  <a href="https://enpora.ai"><img alt="by Enpora" src="https://img.shields.io/badge/by-Enpora-e2d9cb?labelColor=08080c"></a>
</p>

## Arc A580 Fork Highlights (`v1.2.1-a580.5`)

This fork extends [itstxl/arcangel](https://github.com/itstxl/arcangel) for **Intel Arc Alchemist (`Xe-HPG` / 8 GB Arc A580)** running **Qwen4-35B-A3B** on Linux (`xe` driver):

- **A580 Q2 performance (`65k` ctx, 4-bit KV, `UD-Q2_K_XL`):** `1,028.7 t/s` weighted prefill (`1,193.3 t/s` at 22k context), `75.2 t/s` weighted harness decode (`88.5 t/s` copy-heavy refactor, `72.98 t/s` on MMLU-Pro shard 295), with extended context validated up to `256k–384k` (`--n-ctx 262144` / `393216`, 4-bit KV). Full progression and `llama.cpp` comparison: **[a580.md](a580.md)**.
- **A580 Q4 on 32 GB RAM (`UD-Q4_K_XL`, `code/edit/needle`):** Hybrid pinned + pageable host experts past `xe`'s 50% RAM TTM cap (`609.0 t/s` weighted prefill, `55.2 t/s` weighted decode, `66.4 t/s` refactor).
- **Multimodal GPU Vision & MP4 Video:** Native SYCL/XMX GPU vision encoder (`mmproj-F16.gguf`, with optional `libqwen4_vision.so` CPU fallback) plus in-process FFmpeg MP4 decoding (`libqwen4_video.so`, `qwen4-video` target). Supports mixed PNG/JPEG images and MP4 clips in the same session (up to 16 still images or 15 mixed attachments, `< 64 MiB` raw media, clips up to 1 hour, adaptive temporal/spatial budgeting up to `96K` visual tokens per session, M-RoPE KV cache reuse), background `/v1/vision/preencode` pipelining, and session-scoped reusable media references (`ref`) on both private and public endpoints ([image setup](docs/qwen4.md#experimental-image-input), [MP4 input](docs/qwen4.md#experimental-mp4-input)).
- **Alchemist engine optimizations:** SIMD8 XMX prefill, uneven per-layer hot-expert VRAM cache, pinned host token embeddings + compact buffer reuse (`+7` hot-expert slots/layer), unused KV-row cache loans + adaptive prefill seeding, shared rollback/prefill workspace, radix sparse index selection past 64K depth, chained fused MTP speculative drafting, and automatic `xe` vs `i915` L0 handling.
- **Built-in offline Web Chat UI & server features:** Offline chat UI on `GET /` (KaTeX math, sandboxed HTML/SVG preview, image & MP4 video attachments with background pre-encoding progress and reusable media refs, multi-session history, auto/manual context compaction, mobile/PWA layout), optional Tavily web search, restricted `--public-unix-socket`, repetition-loop guard, and optional client-filtered system prompt injection.

**Quick A580 build (Qwen4 only, oneAPI 2026.2 + `ocloc`):**
```sh
git clone https://github.com/LeptonWu/arcangel && cd arcangel
source /opt/intel/oneapi/setvars.sh
cmake -S . -B build -G Ninja -DCMAKE_CXX_COMPILER=icpx -DCMAKE_BUILD_TYPE=Release \
  -DINK_AOT_TARGETS=acm_g10 -DINK_QWEN4_ONLY=ON -DINK_CORE_SHARED=ON -DINK_AOT_JOBS=4
# Requires libavformat-dev libavcodec-dev libavutil-dev libswscale-dev for qwen4-video;
# use target inkling-vision instead of inkling if you also need the optional CPU vision fallback library.
cmake --build build --target inkling qwen4-video
```

---

## Upstream Overview (`itstxl/arcangel`)

**Free, open source, and fully local.** ArcAngel runs
[Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) and
[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), strong coding models, on Intel Xe2 GPUs: the Arc B570 and
B580, the Arc Pro B50, B60 and B70, and the Arc 130V and 140V in Lunar Lake laptops. It serves an OpenAI-compatible
API that [opencode](https://opencode.ai) and other coding agents use directly.

- **Fast.** Kernels tuned to each model. On an Arc B580: ~135 tok/s writing new code with Inkling 2 Mini, ~118 with
  Qwen4-35B-A3B; 4-7x llama.cpp's generation speed on the same card, and 4-7x its prompt speed.
- **Long context.** 96k tokens on a 12 GB card; up to 1M on the Pro cards.
- **Recipes per card.** Each model gets a recipe for each card's memory: everything in VRAM for speed, or experts in
  system RAM for a better quantization or more context.
- **One command.** The installer detects the card, picks the model and sets up the server and opencode,
  natively or in Docker.

## Install

```sh
git clone https://github.com/itstxl/arcangel && cd arcangel
./install.sh
```

It detects your card, asks which model (Inkling 2 Mini or Qwen4-35B-A3B) and which setup you want, shows a plan, and
after one confirmation installs the GPU runtime if needed, downloads the right model, builds the engine for your card
and starts the `arcangel` service. Then pick the model in opencode (**Inkling 2 Mini (ArcAngel)** or
**Qwen4-35B-A3B (ArcAngel)**).

Options, Omarchy bar widget and requirements: [docs/install.md](docs/install.md). Containers:
[docs/docker.md](docs/docker.md) (`ghcr.io/itstxl/arcangel`).

## Models

One install per model: `./install.sh` asks which (`--model inkling` / `--model qwen4` choose directly). Each card
has its own recipes (quantization, context, K/V cache); the installer picks them for the detected card. Numbers below:
Arc B580 (12 GB), the default recipe, through the server, measured 2026-12-04 (v1.2). Short answer, new code and
file rewrite: [bench/requests](bench/requests) at temperature 0; new code after source files as context: 500 tokens
at temperature 1, mean of two seeds.

### <img src="https://cdn-avatars.huggingface.co/v1/production/uploads/680a76de1b8d08640089fab0/r60-JyW_pv4llgjEyDYj9.png" alt="" width="24" height="24"> Inkling 2 Mini

**by Thinking Machines Lab** · `./install.sh` · API model `inkling-2-mini`

A mixture of experts (128 experts, 8 per token) built for coding agents. Everything in VRAM by default, with copy
drafting and the [DFlash2](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) draft model; ~135 tok/s new code,
~270 rewriting a file, prompt reading up to ~2,500 tok/s on a B580.

<details>
<summary><b>Performance and recipes</b></summary>

UD-Q2_K_XL, 96k context, 4-bit K/V cache. llama.cpp (Vulkan, with its DSpark draft model) on the same card and model.

| | ArcAngel | llama.cpp |
|---|---|---|
| Short answer (prose) | **140 tok/s** | |
| New code, short context (1,200 tokens) | **135 tok/s** | 33-38 tok/s |
| Rewriting a file (2,400 tokens) | **272 tok/s** | |
| New code after 4k / 30k / 90k of source files | **117 / 95 / 78 tok/s** | ~18 at 30k / does not fit at 90k |
| Prompt reading at 4k / 30k / 90k | **1,616 / 1,614 / 1,268 tok/s** | ~225 at 4k / does not fit at 90k |

Prompt reading uses what VRAM is left after the weights, the K/V cache and the drafter: with more room (a smaller
context, no drafter, or a larger card) it reaches ~2,500 tok/s.

Speculative decoding (copy drafting and DFlash2) is on by default and leaves the output unchanged: HumanEval /
HumanEval+ score 94.5% / 90.2% with it. Offload setup, other cards and the accuracy checks:
[docs/benchmarks.md](docs/benchmarks.md).

| GPU | Memory | Full VRAM | Offload | Tested |
|---|---|---|---|---|
| Arc B570 | 10 GB | UD-IQ1_S, 32k | UD-Q4_K_XL, 32k | not yet |
| **Arc B580** | 12 GB | UD-Q2_K_XL, 96k | UD-Q4_K_XL, 96k | both |
| Arc Pro B50 | 16 GB | UD-Q2_K_XL, 256k | UD-Q4_K_XL, 256k | not yet |
| **Arc Pro B60** | 24 GB | UD-Q4_K_XL, 256k | UD-Q4_K_XL, 1M | both |
| **Arc Pro B70** | 32 GB | UD-Q4_K_XL, 512k | UD-Q4_K_XL, 1M | full VRAM |
| **Arc 140V** (Lunar Lake) | 32 GB shared | UD-Q4_K_M, 32k | UD-Q2_K_XL, 96k | full VRAM |
| Arc 130V (Lunar Lake) | 32 GB shared | UD-Q4_K_M, 32k | UD-Q2_K_XL, 96k | not yet |
| Arc 130V / 140V (Lunar Lake) | 16 GB shared | UD-Q2_K_XL, 32k | UD-IQ1_S, 64k | not yet |

**Offload** keeps the experts of the 12 layers that run once per token in system RAM and computes them on the
CPU alongside the GPU (needs ~32 GB of RAM); on Lunar Lake, whose GPU shares the system's memory, it is a smaller
quant with more context instead. Two of the same card can split the model between them
(experimental). Recipes: [cards.tsv](cards.tsv).

</details>

### <img src="https://cdn-avatars.huggingface.co/v1/production/uploads/6215ca5692c0ecfba9186921/hrRM50-6XcdWgg2AKpENG.jpeg" alt="" width="24" height="24"> Qwen4-35B-A3B

**by Qwen** · `./install.sh --model qwen4` · API model `qwen4-35b-a3b`

The private and public chat APIs accept mixed PNG/JPEG images and MP4 video
clips (up to 16 images or 15 mixed attachments, `< 64 MiB` total raw media,
clips up to 1 hour, `96K` visual token budget per session) using the GPU vision
encoder (with optional CPU fallback via `inkling-vision`, which fetches the
pinned `llama.cpp` submodule from GitHub; initialize offline with
`git submodule update --init --depth 1 -- third_party/llama.cpp`) and
`libqwen4_video.so` (`qwen4-video`). See
[Qwen4 image](docs/qwen4.md#experimental-image-input) and
[MP4 video](docs/qwen4.md#experimental-mp4-input) documentation.

A mixture of experts (256 experts, 8 per token, 3B active) with hybrid attention (Gated DeltaNet + sparse attention)
and a built-in MTP block, which ArcAngel uses for drafting. Its experts stay in pinned system RAM with a hot-expert
cache on the card (the experts it misses computed by the CPU), so every card runs both recipes; ~118 tok/s new code
on a B580.

<details>
<summary><b>Performance and recipes</b></summary>

96k context, MTP drafting + copy drafting. Q2: UD-Q2_K_XL, 8-bit K/V cache; Q4: UD-Q4_K_XL, 4-bit K/V cache (on a
12 GB card ~86 of its 256 experts a layer fit the card's cache; the CPU computes the ones a token misses, from system
RAM, so Q4 runs at ~85% of Q2's speed; larger cards keep more of them).

| | Q2 | Q4 | llama.cpp, Q2 |
|---|---|---|---|
| Short answer (prose) | **92 tok/s** | 81 tok/s | 23 tok/s |
| New code, short context (1,200 tokens) | **118 tok/s** | 101 tok/s | 23 tok/s |
| Rewriting a file (1,600 tokens) | **164 tok/s** | 145 tok/s | 23 tok/s |
| New code after 4k / 30k / 90k of source files | **98 / 92 / 83 tok/s** | 86 / 79 / 76 tok/s | 22 at 4k / 1.8 at 30k |
| Prompt reading at 4k / 30k / 90k | **1,296 / 1,302 / 1,276 tok/s** | 1,056 / 1,064 / 1,057 tok/s | 307 at 4k / 38 at 30k |

llama.cpp: Vulkan, the same quant, context and 8-bit K/V cache, the experts of 16 layers in system RAM (the least
that loads; it slows down sharply past ~14k tokens there), no drafting (its server does not use Qwen4's MTP block).

| GPU | Memory | Q2 (`--setup q2`) | Q4 (`--setup q4`) | Tested |
|---|---|---|---|---|
| Arc B570 | 10 GB | UD-Q2_K_XL, 64k, 4-bit K/V | UD-Q4_K_XL, 32k, 4-bit | not yet |
| **Arc B580** | 12 GB | UD-Q2_K_XL, 96k, 8-bit | UD-Q4_K_XL, 96k, 4-bit | both |
| Arc Pro B50 | 16 GB | UD-Q2_K_XL, 384k, 8-bit | UD-Q4_K_XL, 192k, 8-bit | not yet |
| Arc Pro B60 | 24 GB | UD-Q2_K_XL, 1M, 8-bit | UD-Q4_K_XL, 768k, 8-bit | not yet |
| Arc Pro B70 | 32 GB | UD-Q2_K_XL, 1M, 8-bit | UD-Q4_K_XL, 1M, 8-bit | not yet |

System RAM for the experts and the n-gram table: 32 GB for Q2, 48 GB recommended for Q4. Each recipe uses an 8-bit
K/V cache where the card can spare the memory and 4-bit where it cannot (the cache of experts gets the rest). Lunar
Lake has no Qwen4 recipe yet. Recipes: [cards-qwen4.tsv](cards-qwen4.tsv); details: [docs/qwen4.md](docs/qwen4.md).

</details>

## Usage

```sh
systemctl --user start arcangel     # or in the foreground: server/run.sh
journalctl --user -u arcangel -f    # logs
```

The API is at `http://127.0.0.1:8082/v1` (model `inkling-2-mini`, or `qwen4-35b-a3b`; localhost only). Settings, conversation
caching and two cards: [docs/usage.md](docs/usage.md).

## How it works

Inkling 2 Mini is a mixture of experts (128 experts, 8 per token) whose 24 layers run as 48 visits; Qwen4-35B-A3B
has its own engine (hybrid attention, hyper-connections, experts streamed from system RAM). ArcAngel is SYCL C++ on
Level Zero, with kernels tuned to each model it runs:

- **Per-format kernels** for every weight format in the model's quantizations, bit-exact with ggml, repacked
  at load into GPU-friendly layouts.
- **Prompt reading** on the XMX matrix units; **generation** as a recorded SYCL graph with int8 experts and
  attention; an 8- or 4-bit K/V cache.
- **Expert offloading** with AVX2 CPU kernels beside the GPU and a VRAM cache of the most-used experts.
- **Speculative decoding** with batched verification, copy drafting and the DFlash2 draft model, sampling on
  the GPU.

## Documentation

- [Install](docs/install.md), [Docker](docs/docker.md) and [Usage](docs/usage.md): setting up and running it
- [Benchmarks](docs/benchmarks.md) and [PERF.md](PERF.md): results per card, and how the speed was reached
- [SPEC.md](SPEC.md) and [Development](docs/development.md): the forward pass, building and testing
- [CHANGELOG.md](CHANGELOG.md): releases, stable (`main`, tagged `vX.Y.Z`) and nightly (`nightly`)

## Contributors

[@itstxl](https://github.com/itstxl) (engine, installer, recipes) ·
[@vvoland](https://github.com/vvoland) (Docker and Compose, template sandbox) ·
[@alpha2beta](https://github.com/alpha2beta) (Lunar Lake, kernels, speculative decoding) ·
[@marcellbaan](https://github.com/marcellbaan) (first Docker image, Arc Pro B60) ·
[@prg3](https://github.com/prg3) (multi-GPU device selection)

<br>

<p align="center">
  <a href="https://enpora.ai"><img src="docs/brand/enpora.png" alt="Enpora" width="44"></a>
</p>
<p align="center">
  <sub>ArcAngel is an open-source project by <a href="https://enpora.ai">Enpora</a>.</sub><br>
  <sub><a href="LICENSE">MIT license</a> · the model and tokenizer are Apache-2.0, downloaded, not included (<a href="NOTICE">NOTICE</a>)</sub>
</p>

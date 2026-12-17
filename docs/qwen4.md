# Qwen4-35B-A3B in ArcAngel (work in progress)

A second model, with its own engine: nothing here changes how Inkling 2 Mini runs. The model code shares only the
GGUF reader, the device layer, the quant formats and the offload machinery with the Inkling engine.

Files: `unsloth/Qwen4-35B-A3B-GGUF`, `UD-Q2_K_XL/` (2 shards: `-00001-of-00002.gguf` 16.2 GB holds the model,
`-00002-of-00002.gguf` 11.5 GB only the n-gram table `per_layer_token_embd.weight` in IQ4_NL; the MTP block is in the
first shard). Reference: llama.cpp `74e7f44` ("model: qwen4", ggml-org/llama.cpp#33626), `src/models/qwen4exp.cpp`,
built CPU-only in `~/.local/src/llama.cpp-qwen4/build-cpu`.

## Experimental image input

Start with `--mmproj` to accept up to 16 user PNG/JPEG images. The server
uses the GPU vision encoder when available. Set `ARCANGEL_VISION_CPU=1`
to use the optional CPU library. Each image produces up to 1024 visual
tokens. Resend media for follow-ups that need it. Use trusted files only.
The image decoder runs in the server process. Remote URLs are unsupported.

The Qwen4 native installer builds the vision library automatically. The first
vision build fetches the [llama.cpp submodule](../third_party/README.md)
from GitHub at the commit recorded by ArcAngel. It links the CPU libraries
into `libqwen4_vision.so`. OpenBLAS, AOCL and a system GGML package are optional.
The text-only `inkling` target skips the download.

For an offline worker, initialize the submodule **before** copying the
checkout to the worker. Run the same command before a direct Docker build.
The installer does this automatically when building a local Docker image.

```sh
git submodule update --init --depth 1 -- third_party/llama.cpp
```

For Debian 13 on x86-64 with AVX2, FMA, F16C and BMI2, install the common
build tools below if missing. The main engine still needs the usual Intel
oneAPI compiler and Arc runtime. Use the existing Python environment from
the installer, or install `server/requirements.txt` in `server/.venv`.

```sh
sudo apt-get install git ca-certificates build-essential cmake ninja-build libgomp1 python3-venv
```

For an existing build directory run `cmake --build build --target inkling-vision`
after reconfiguring CMake. To start from a clean checkout on the A580, run

```sh
source /opt/intel/oneapi/setvars.sh
cmake -S . -B build -G Ninja -DCMAKE_CXX_COMPILER=icpx -DCMAKE_BUILD_TYPE=Release \
  -DINK_AOT_TARGETS=acm_g10 -DINK_QWEN4_ONLY=ON
cmake --build build --target inkling-vision
```

This produces `build/libinkling.so` and `build/libqwen4_vision.so`. The existing
`inkling` target remains text-only. To build just the CPU library,
run `tools/build_qwen4_image.sh`. Set `ARCANGEL_IMAGE_JOBS` to limit
concurrent CPU compilation jobs (default 3). For a nonstandard build
directory, pass `--lib /path/to/libinkling.so` to the server. It looks for
the vision library beside the language library.

Keep the two language shards and [F16 projector](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/mmproj-F16.gguf)
in the model directory. Only the weights are external to the C++ build.
Start the private server on the Ryzen 7 3700X with the following command.
Adjust the model path for other installations.

```sh
models="$HOME/.local/share/arcangel/models/Qwen4-35B-A3B"
export ARCANGEL_MODEL="$models/Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf"
export ARCANGEL_MMPROJ="$models/mmproj-F16.gguf"
export ARCANGEL_IMAGE_THREADS=8
server/run.sh --port 8082
```

You can also set these variables in `~/.config/arcangel/arcangel.env`.
The CLI option `--mmproj` overrides the environment. Omit both settings
to disable image input. With a source-built Docker image, pass the
projector path as seen inside the container. The private endpoint lists
`image` in `/v1/models` only when enabled.

Send a local screenshot from another shell. The complete data URI must fit
within 12 MiB and any smaller server request limit.

```python
import base64, json, pathlib, urllib.request

data = base64.b64encode(pathlib.Path("screenshot.png").read_bytes()).decode()
parts = [
    {"type": "image_url", "image_url": {"url": "data:image/png;base64," + data}},
    {"type": "text", "text": "What error message is visible?"},
]
body = {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": parts}]}
req = urllib.request.Request("http://127.0.0.1:8082/v1/chat/completions",
                             json.dumps(body).encode(), {"Content-Type": "application/json"})
print(json.load(urllib.request.urlopen(req))["choices"][0]["message"])
```

### Experimental MP4 input

Install the FFmpeg development packages and build the optional decoder
with the system C++ compiler. On Debian or Ubuntu, from the repository root, run

```sh
sudo apt install pkg-config libavformat-dev libavcodec-dev libavutil-dev libswscale-dev
cmake -S tools/video -B build/video -DCMAKE_BUILD_TYPE=Release -DCMAKE_LIBRARY_OUTPUT_DIRECTORY="$PWD/build"
cmake --build build/video
```

In an existing SYCL build, `cmake --build build --target inkling-vision qwen4-video`
builds both encoders and the decoder. The server loads `libqwen4_video.so`
beside `libinkling.so`. The Docker serving image supports
`--build-arg WITH_FFMPEG=1`. Use the same F16 projector as for images.

The [C interface](../tools/video/video.h) reads MP4 bytes directly from
memory through a seekable AVIO context. Python calls `ink_video_decode_budget`
via ctypes. No executable, temporary file or pipe is needed for serving.
The frame callback receives a borrowed RGB24 buffer, and Python copies
each sample before returning. Streaming responses include SSE comments
such as `: video frames=3` so the web UI can show the sample count.
Disconnects trigger cooperative cancellation during demuxing and decoding.
There is no hard wall-clock timeout or process isolation. A running codec
call may finish before cancellation takes effect.

Rebuild both the decoder and the model library for the 96K budget and
expanded multimodal layout. With the projector and both libraries loaded,
public and private endpoints advertise `video` in `/v1/models`. Both accept
the same inline user attachments. Existing public text, queue and rate
limits still apply. Audio is ignored. Remote URLs are unsupported.
Keep FFmpeg patched, particularly when exposing the in-process decoder to
untrusted uploads.

- All images and videos in the submitted history must total **less than
  64 MiB** before base64 encoding. This applies to a single MP4, mixed
  media and image-only requests on both endpoints.
- Requests containing video allow up to 15 attachments. PNG, JPEG and
  MP4 parts can be interleaved. Each clip can run up to one hour and
  has its own timeline.
- The chat UI accepts uploads, drops and clipboard files. It resends the
  newest attachments that fit and marks omitted media in the text.

```python
import base64, json, urllib.request
from pathlib import Path

clip = base64.b64encode(Path("clip.mp4").read_bytes()).decode("ascii")
parts = [
    {"type": "video_url", "video_url": {"url": "data:video/mp4;base64," + clip}},
    {"type": "text", "text": "Describe what changed, in chronological order."},
]
body = {"session_id": "example-chat-1", "messages": [{"role": "user", "content": parts}], "max_tokens": 256}
req = urllib.request.Request("http://127.0.0.1:8082/v1/chat/completions",
                             data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
with urllib.request.urlopen(req) as response:
    print(json.load(response)["choices"][0]["message"])
```

### Video pre-encoding

Selecting an MP4 starts an upload to `POST /v1/vision/preencode` before
the user sends a message. The UI batches pending images and clips to
plan their shared budget. Changing the selection cancels the previous
batch. The server samples frames and caches their visual embeddings
under the same scheduler used by chat. A draft does not reserve session
tokens or run language model prefill.

For one clip, send `{"video_url": "data:video/mp4;base64,..."}`. For a
mixed selection, send `{"session_id": "...", "attachments": [...]}` with
the same media parts and attachment IDs used by chat, without text.
The response includes aggregate `tokens`, `cached`, `encode_s` and ordered
per-attachment `tokens`, `groups` and `cached` fields. The existing
single-image endpoint still accepts `image_url`.

With a stable `session_id`, the response also includes an opaque `ref`
for each entry in `attachments`, or at the top level for single-image
pre-encoding. Send `{"type":"video_url","video_url":{"ref":"…"}}` or
`{"type":"image_url","image_url":{"ref":"…"}}` with the same attachment
ID in subsequent requests. Each reference belongs to one session on one
endpoint. The server checks the original byte count and digest even
when no file data is sent. It retains at most 4096 references to cached
features, with no original MP4 or image bytes in the reference table.

The web UI waits for in-flight uploads before sending. On expiration,
eviction, or a changed plan, it retries once with inline media. Clients
should handle HTTP 409 or a `media_cache_miss` error in the SSE stream.
Streaming clients may request `return_media_refs: true` to receive updated
references by attachment ID in a `media_refs` event after inline recovery.
The server keeps 64 recent sampling plans. Embeddings share a 768 MiB
limit. References and embeddings each expire after 30 minutes.

A worker thread runs FFmpeg while the scheduler thread encodes pairs
in order. The queue holds at most two pending pairs. The decoder waits
for the third sample or EOF to disambiguate two-sample clips. The UI
estimates progress from file size, duration, dimensions and the visual
budget. Progress stays below 100% until the response arrives.

In Q2 run `221317_qwen4-video`, a synthetic 12-second 1080p30 H.264 clip
took 4.38 seconds to pre-encode compared with 5.12 seconds in an earlier
serial run. Both produced 12,096 visual tokens. The initial JSON request
was 9,661,464 bytes, the chat request 372 bytes and the follow-up 524 bytes.
These times exclude upload and language model prefill.

### Visual token accounting

The session limit is **98,304 visual tokens**. One video can use the
entire amount. Text, timestamps and generated tokens use model context
separately. When no visual tokens remain, follow-up text and previously
submitted attachments are allowed. Start a new session for new media.
The model context must also fit the template, history, and reply. Use
`--n-ctx 131072` or larger to allow the full visual budget with text.
The server default context of 32768 limits sampling accordingly.

The UI sends a stable `session_id` and an `attachment_id` per file. API
clients should use an opaque random session ID per chat and reuse each
attachment ID on retries and history replay. Identical files attached
again should receive fresh IDs. Without attachment IDs, matching uses
the data URI digest and occurrence number. Without a session ID only the
submitted history is counted. The server keeps token counts, digests and
sampling parameters in memory for the 256 most recently updated sessions.
Restarting or evicting a session loses its ledger. Omitted attachments
still consume quota while recorded, but must be resubmitted for the model
to see them. This accounting is independent of the embedding cache.

Read `timings.image_tokens`, `video_tokens`, `visual_tokens` and
`visual_token_limit` in a completion or the last streaming chunk with
`stream_options.include_usage`. The server logs both counts and the total.
The video group count refers to the current prompt.

Use `--video-token-budget` to lower the per-video maximum or send
`video_token_budget` between 256 and that maximum (default 98304).
Earlier clips keep their sampling plans. New stills are accounted for
before the remaining budget is divided among new clips in the same turn.
Each grid costs width × height in tokens. Short clips use at most 2 FPS
and up to 1024 tokens per grid. Longer clips trade spatial detail for more
sample times, up to 768 groups or 1536 samples. The decoder seeks via
keyframes for gaps over two seconds. Sparse sampling can miss brief events.

The source limit is 16,777,216 pixels per frame subject to codec alignment.
Scaled frames use multiples of 32 pixels, 96–2048 per side, up to 1,048,576
pixels total. Decoding limits per MP4 are 64 streams, 131072 packet reads
and 65536 decoded frames. Clips longer than 16 seconds require duration
metadata. Poor indexes or long gaps between keyframes may exhaust the
decode limits.

Two consecutive RGB frames use the two temporal patch weights to produce
one embedding grid. An odd tail repeats the last frame. For exactly two
samples the server pairs each frame with itself, giving the endpoints
distinct timestamps at 0.0 and 0.5 seconds. Each group has its actual
sample-time midpoint and a `<|video_pad|>` span.

Run `python -m unittest discover -s tests -p 'test_qwen4_video.py'` in the
server environment. Set `QWEN4_IMAGE_MODEL` and `QWEN4_IMAGE_PROJECTOR` to
enable CPU and tokenizer checks. With the full model and both libraries
built, add `QWEN4_VIDEO_GPU=1` for the GPU vs CPU embedding comparison.

### A580 video verification

From the main checkout, submit the video worktree when the runner is idle.
The script uses temporary Unix sockets for its own server and requires
the `ffmpeg` executable only to generate test inputs. It runs CPU/GPU
comparisons before starting HTTP and checks the streaming progress events.

```sh
ci/a580/submit_job.sh --worktree qwen4-video --non-blocking --build 1 --targets "inkling-vision qwen4-video" --script bench/run_a580_qwen4_video.sh --script-args Q2 --timeout 900 --wait-timeout 1200
ci/a580/submit_job.sh --worktree qwen4-video --non-blocking --build 0 --script bench/run_a580_qwen4_video.sh --script-args Q4 --timeout 900 --wait-timeout 1200
```

Use `--script-args "Q2 full"` to exercise a 96-second 1024×1024 clip
at 2 FPS with a 131072-token context and KV4. The test checks exactly
98304 visual tokens, a cached text follow-up and rejection of both a new
image and a new clip. Use `"Q4 full"` for the same check on Q4.
In Q2 run `213940_qwen4-video`, the model received 99,298 prompt tokens,
including 98,304 visual tokens from 192 samples. First content took
114.26 seconds, including 79.53 seconds of prefill. The text follow-up
reused all 96 grids, processed 22 new tokens and took 0.35 seconds.
Peak sampled resident VRAM was 7831 MiB. Q4 run `214326_qwen4-video`
used the same input and took 292.16 seconds to first content with 257.17
seconds of prefill. Its follow-up processed 25 new tokens in 0.40 seconds
to first content. Peak sampled resident VRAM was 7744 MiB. Both models
correctly identified red followed by blue and rejected new attachments
in the full session.

Use `"Q2 capacity"` or `"Q4 capacity"` to repeat
the following 32K per-video measurements with a 65536-token context.

The A580 returned red followed by blue in all cases. Times are seconds
to first streamed content over a local Unix socket with the model loaded.
The moving test pattern changes background color halfway through. The
1080p file uses B-frames and an MP4 free box. The historical measurements
used a 128 MiB upload. The current test pads it to 64 MiB minus one byte
to comply with the shared upload limit.

| Source | Samples | Scaled pixels | Visual tokens | Q2 (212911) | Q4 (184911) |
| --- | ---: | --- | ---: | ---: | ---: |
| 1 hour, UHD, 0.2 FPS | 512 | 480×256 | 30720 | 56.65 | 76.96 |
| 32 s, 1024×1024, 2 FPS | 64 | 1024×1024 | 32768 | 36.63 | 57.49 |
| Same clip with 4096 budget | 24 | 576×576 | 3888 | 4.73 | 7.10 |
| 120 s, 1080p, 30 FPS | 124 | 992×544 | 32674 | 40.63 | 61.73 |

The Q2 follow-up for the last clip processed only 22 new tokens and took
1.05 seconds to first content. Peak sampled resident VRAM was 7923 MiB
on Q2 and 7982 MiB on Q4 in these runs. These synthetic inputs exercise
separate limits and do not establish real-world motion accuracy.

With the F16 projector, Q2 and Q4 gave the same embedding comparisons
against mtmd. A and B are solid red and blue. The pattern combines a
gradient and its vertical reflection.

| Input | Grid | Cosine | Max absolute error |
| --- | --- | ---: | ---: |
| A+A | 6×4 | 0.9999991 | 0.000861 |
| A+B | 6×4 | 0.9999997 | 0.000349 |
| B+A | 6×4 | 0.9999902 | 0.002781 |
| Pattern | 10×6 | 0.9999986 | 0.002153 |
| Still PNG | 6×4 | 0.9999985 | 0.001397 |

With KV4, a 65536-token window and greedy decoding, both models answered
red → blue, blue → red, then red → blue on 192×128 MP4s with identical
110-token prompts. The server reused both cached embeddings on reversal
and repeat, and processed all 110 prompt tokens again. Both models also
passed the three-sample odd tail, both two-sample orders, PNG and text
checks. Both six-frame orders passed with a color change inside the
middle pair. Only that pair needed encoding. Q2 run `213639_qwen4-video`
and Q4 run `214210_qwen4-video` also passed the public mixed-input test.
Both returned red for the still and blue for the last frame, with 24
image and 48 video tokens. Invalid
MP4 data returned HTTP 400 on both sockets in non-streaming mode.

| Model and job on 2026-12-16 | Cold pair encodes | Cold prefill | First content (cold / reverse / repeat) | Sampled peak VRAM |
| --- | --- | --- | --- | --- |
| Q2 `182627_qwen4-video` | 290 + 90 ms | 796 ms | 1183 / 510 / 489 ms | 7864 MiB |
| Q4 `182823_qwen4-video` | 290 + 80 ms | 1223 ms | 1605 / 526 / 564 ms | 7943 MiB |

These are single runs after server startup. First content includes upload,
FFmpeg, encoding and prefill. The server reports model prefill separately
in `timings.prefill_s`. The benchmark samples resident local memory from
DRM fdinfo every 100 ms. Both encoders borrowed 166.6 MiB of engine
scratch and streamed 849.2 MiB of pinned host weights.

The prompt format matters. With timestamps rounded to tenths, Q4 named
only the first color on a cold start, even with MTP disabled. Exact
quarter-second midpoints passed this check. Q4 also misidentified the
last color when the entire clip occupied one merged grid, motivating
the two-sample exception above. These synthetic checks do not establish
accuracy for motion within a group or for natural scenes.

### Test the vision library directly

The Python wrapper needs the Qwen4 vocabulary from the language GGUF
and the projector. It does not start a server or load the SYCL engine.
Pass multiple files to test reuse within the same process.

```sh
server/.venv/bin/python server/qwen4_image.py --model "$ARCANGEL_MODEL" \
  --mmproj "$ARCANGEL_MMPROJ" --threads 8 screenshot.png photo.jpg
```

For programmatic use, run from the repository root.

```python
import os
from pathlib import Path
from server.qwen4_image import Vision

with Vision(os.environ["ARCANGEL_MODEL"], os.environ["ARCANGEL_MMPROJ"], threads=8) as vision:
    width, height, rows = vision.process(Path("screenshot.png").read_bytes())
    assert rows.shape == (width * height, 2048)
```

The [C API](../tools/vision/vision.h) exposes `ink_vision_init`,
`ink_vision_process`, `ink_vision_error` and `ink_vision_free`. Each array
has independent storage and remains valid after another call or close.
The wrapper serializes processing and cleanup on the same handle. Run
the optional native reuse and malformed-image tests with

```sh
QWEN4_IMAGE_MODEL="$ARCANGEL_MODEL" QWEN4_IMAGE_PROJECTOR="$ARCANGEL_MMPROJ" \
  server/.venv/bin/python -m unittest tests/test_qwen4_image.py
```

### HTTP verification

To exercise a running server with three same-size images, run this from the
repository root in a second shell.

```sh
QWEN4_IMAGE_ENDPOINT=http://127.0.0.1:8082/v1/chat/completions \
  server/.venv/bin/python -m unittest tests/test_qwen4_image.py
```

The A580 shared-library HTTP tests passed for Q2
(`2026-12-15_201738_perf-router-prefill`) and Q4
(`2026-12-15_202009_perf-router-prefill`) with KV4 and a 65536-token
window. Both models answered red, blue, red on three 288×192 PNGs
with identical prompt tokens. The public endpoint advertised text only
and rejected each image. Both servers exited cleanly through `/exit`.
The second job also exercised the Python wrapper without the GPU engine,
including a truncated JPEG and a change in image dimensions.
These checks do not measure text throughput or precise object localization.

To repeat on the shared A580 runner, submit each quantization separately.

```sh
./ci/a580/submit_job.sh --build 1 --targets inkling-vision --script bench/run_a580_qwen4_image.sh --script-args Q2
./ci/a580/submit_job.sh --build 0 --script bench/run_a580_qwen4_image.sh --script-args Q4
```

### CPU image encoding on the Ryzen 7 3700X

Set `ARCANGEL_IMAGE_THREADS=8` when launching the server on this host.
The library defaults to four threads. Rebuild it with `tools/build_qwen4_image.sh`
after updating its source. The benchmark measures initialization once per thread count and times each image separately. Run

```sh
OPENBLAS_NUM_THREADS=1 server/.venv/bin/python bench/qwen4_image_cpu.py \
  "$ARCANGEL_MODEL" "$ARCANGEL_MMPROJ" --threads 4 8 16
```

By default the benchmark generates solid PNGs. Pass `--jpeg PATH` for the
640×480 input to use a JPEG as in the original measurements.

Historical results below used the original one-shot executable. CI job `2026-12-15_191809_perf-router-prefill` used the Q2 vocabulary and
the F16 projector on the A580 host. Each entry is the median of three
fresh helper processes in seconds, including startup, model loading, image
decoding, encoding, transfer to Python and validation. The checksum check
read the projector before timing, so these are warm filesystem results.
Language prefill and generation are excluded.

| Input | Visual tokens | 4 threads | 8 threads | 16 threads |
|---|---:|---:|---:|---:|
| 288×192 solid PNG | 54 | 1.178 | 0.846 | 0.976 |
| 640×480 JPEG | 300 | 4.883 | 2.897 | 3.617 |
| 1920×1080 solid PNG | 1008 | 21.320 | 12.136 | 15.832 |

All outputs had cosine similarity 1.000000 to the first four-thread result
for the same image at six decimal places. These inputs measure latency
and numerical consistency.

### Ryzen CPU experiments

The A580 runner mirrors the checkout with `rsync -a`. Keep the initialized
submodule inside the worktree and large scratch builds outside it. This
checkout uses a relative symlink from `tmp` to `../perf-router-prefill-tmp`.
Only the experimental BLAS probes need libraries staged separately in
`bench/q2_inputs/vision/`. The normal build uses the projector under `/models`.

In job `2026-12-15_193224_perf-router-prefill`, a GGML scheduler callback
timed each operation during a separate run with the original CPU backend.
The callback can change scheduling, so use these numbers for attribution
only. The latency comparisons below omit the callback.

| Input | Graph | Matrix multiplication | Flash Attention | Remaining graph |
|---|---:|---:|---:|---:|
| 300 tokens | 2.481 s | 1.850 s | 0.450 s | 0.181 s |
| 1008 tokens | 11.648 s | 6.162 s | 4.638 s | 0.848 s |

At 1008 tokens the helper also spent 0.216 s on startup and vocabulary,
0.160 s loading the projector and 0.033 s preprocessing. Keeping the
projector resident alone would address a small part of the 12 s total.

The binding experiment used `OMP_PROC_BIND=close` and eight explicit
OpenMP places with one logical CPU per physical core (0 through 7 here).
The BLAS probes explicitly selected the GGML BLAS device in libmtmd,
configured eight BLAS threads, kept Flash Attention on the CPU and
confirmed matrix multiplication reached the BLAS backend. Linking a
BLAS library alone does not select this path in the CPU helper.

The following medians are in seconds across three runs at eight threads.
Each job used the same F16 projector, Q2 vocabulary, 640×480 JPEG and
1920×1080 solid PNG. Compare each variant with its own job's baseline.
The baseline libraries used `-march=native` on the development machine.
For the Zen 2 build, the same llama.cpp revision was rebuilt with
`-DGGML_NATIVE=OFF -DCMAKE_C_FLAGS=-march=znver2 -DCMAKE_CXX_FLAGS=-march=znver2`.

| CI job time (Pacific, 2026-12-15) | Variant | 300 tokens | 1008 tokens |
|---|---|---:|---:|
| 193224 | Baseline | 2.910 | 12.092 |
| 193224 | Physical core binding | 2.881 | 11.961 |
| 193224 | OpenBLAS 0.3.29 OpenMP | 2.776 | 10.572 |
| 193224 | OpenBLAS with binding | 2.786 | 10.465 |
| 193559 | Baseline | 2.895 | 12.036 |
| 193559 | Zen 2 | 2.914 | 12.083 |
| 193559 | Zen 2 with OpenBLAS | 2.787 | 10.675 |
| 193559 | Zen 2 with OpenBLAS and binding | 2.788 | 10.526 |
| 194030 | Baseline | 2.901 | 12.003 |
| 194030 | OpenBLAS | 2.778 | 10.600 |
| 194030 | AMD AOCL-BLIS 5.0 | 2.538 | 10.356 |
| 194030 | AMD AOCL-BLIS with binding | 2.475 | 10.441 |

Zen 2 compiler tuning alone gave no gain. Explicit core binding saved
about 1% on the baseline. On the JPEG, OpenBLAS yielded embedding cosine
similarity 0.999378 and maximum absolute element difference 0.225 versus
the baseline. The same metrics for the solid PNG were 1.000000 and 0.000807.
These are experimental helper builds. The shared library uses GGML CPU.

AMD BLIS revision `34d4bbade33a4384cfaff2208c833fc33a311c5d` was built
with `./configure --enable-cblas --enable-threading=openmp --disable-static zen2`.
It saved 1.65 s (13.7%) on the larger image without binding. Binding
helped the JPEG but slightly slowed the larger input. The JPEG embedding
cosine was 0.999208 and the maximum absolute difference was 0.254.

In the same job, Q2 KV4 at 65536 context with greedy decoding and
reasoning off transcribed three synthetic 640×480 code screenshots with
28, 17 and 13 px monospace fonts. GGML, OpenBLAS and AMD BLIS all matched
the three expected lines exactly after trimming surrounding whitespace.
This small check called `Server.generate` directly. It does not establish
general OCR equivalence or exercise the HTTP transport.

Local experiment files are under `build/vision-exp/` in this worktree
and excluded from sync. To repeat the last job with the same binaries,
copy the contents of `build/vision-exp/staged/` into the existing
`bench/q2_inputs/vision/` and submit `bench/q2_inputs/vision/final.sh`
through the A580 wrapper with `--build 0`. The helper probes link the
experimental libraries independently of the production build.

## Architecture (from the GGUF and the reference)

- `qwen4exp`, 41 blocks: 40 trunk layers + 1 MTP block (`nextn_predict_layers = 1`). n_embd 2048, vocab 248,320.
- Layer il is linear attention (Gated DeltaNet) unless (il + 1) % 4 == 0: 30 DeltaNet, 10 "Qwen Sparse Attention"
  (QSA) layers (3, 7, ..., 39; the MTP block is QSA too).
- **Hyper-connections** instead of a residual stream: `hc = 4` copies of the 2048 residual ([n_embd, 4] per token),
  rank 256. Before each mixer (attention, then FFN):
  `xn = rmsnorm_per_stream(x) * hc_norm` (weights [n_embd, 4], already 1 + w), flattened to 8192;
  `[lo | inject] = (hc_down_inject . xn) / 4` (260 rows: 256 lo + 4 inject); `gate = hc_up . silu(lo)` (8192);
  `mixed = mean over the 4 streams of xn * sigmoid(gate)`; the block runs on `mixed`.
  After it: `x_s += block_out * 2 * sigmoid(inject_s)` for each stream s.
  Embedding: the 4 streams start as copies of the token embedding. Output: the same mixer with `output_hc_*`
  (no inject) is the final norm, then `output.weight` (Q6_K, 248,320 rows).
- **N-gram embedding (PLE)** at layer `ple.layers = [1]` (before its attention mixer): 16 heads (8 bigram, 8
  trigram); each head's row = `hash % head_vocab_sizes[h] + head_offsets[h]` with `hash = XOR_j tok[p - j] *
  layer_multipliers[j]` (uint64), EOS (248044) or a missing predecessor cuts the window (reads as EOS). Rows are
  128 wide (table [128, 160M], IQ4_NL), concatenated to 2048. Then `key = ple_key . e` (8192), `value = ple_value . e`
  (2048), per-stream rmsnorm of key and of the hidden (query), `s = sum(key * query) / sqrt(2048)` per stream,
  `gate = sigmoid(sign(s) * sqrt(max(|s|, 1e-6)))`, `gated = value * gate` (per stream), `conv = silu(depthwise causal
  conv over time, kernel 4, dilation 3, of rmsnorm_per_stream(gated) * ple_norm_conv)` (8192 channels, history kept
  per sequence), `x += gated + conv`.
- **Gated DeltaNet** (30 layers): `qkvz = attn_qkv_gate . x` (12288: q 16x128, k 16x128, v 32x128, then z 32x128);
  `[beta | alpha] = ssm_beta_alpha . x` (32 + 32); 4-tap causal conv (`ssm_conv1d`, history 3) + silu over the 8192
  q|k|v channels; q, k L2-normalised per head (`rms_norm(eps / 128) / sqrt(128)`); `beta = sigmoid(beta)`,
  `g = softplus(alpha + ssm_dt) * ssm_a` (ssm_a = -exp(A_log)); per value head h (key head h % 16), state S 128x128:
  `S *= exp(g); delta = beta * (v - S^T k); S += k (x) delta; o = S^T q / sqrt(128)`; then
  `rmsnorm(o) * ssm_norm * sigmoid(z)` per head, `ssm_out` (4096 -> 2048).
- **QSA** (10 layers): `wq` gives [q | gate] interleaved per head (16 heads x 256 x 2); q, k per-head rmsnorm
  (`attn_q_norm`, `attn_k_norm`); 2 KV heads of 256; interleaved M-RoPE on 64 of the 256 dims (sections 11, 11, 10;
  base 1e7; text: all position components equal); scale 1/16; attention over the cells the indexer keeps; output
  `* sigmoid(gate)`, `wo`.
  Indexer: `k_raw = index_k_proj . x` (128, no norm, cached); blocks of 4 consecutive cells pooled (mean of the raw
  keys, then rmsnorm `index_k_norm`, then RoPE at the block's first position); `q_idx = rope(rmsnorm(index_q_proj . x
  per 4 heads))`; block score = `sum_heads relu(q_h . k_pool) / sqrt(128)` (the "lightning indexer" with unit
  weights); keep the top `2048 / 4 = 512` blocks plus the incomplete tail block. Up to 2048 + 3 cells per query.
- **MoE**: 256 experts, top 8 by softmax, weights renormalised; expert width 512 (gate/up IQ3_XXS, down IQ3_S or
  IQ4_XS); a shared expert (512 wide, Q5_K) gated by `sigmoid(ffn_gate_inp_shexp . x)`.
- **MTP**: `h = rmsnorm_per_stream(trunk residual) * hnorm`, `e = rmsnorm(tok_embd(next token)) * enorm`
  broadcast to the 4 streams, `x = eh_proj . [e ; h]` per stream, one QSA block with its MoE, `nextn.hc_head_*` mixer,
  shared `output.weight`. Its residual feeds the next draft step.

Sizes (UD-Q2_K_XL): experts ~12.8 GB (40 layers x ~320 MB), dense + mixers ~2.2 GB, LM head 0.42 GB, embedding
0.29 GB (IQ4_NL). Per token ~1.2-1.5 GB. On a 12 GB B580 the experts are partly in system RAM (offload).
KV: 10 QSA layers x 2 heads x 256 x (K + V): ~1 GB at 96k with 8 bits; DeltaNet state 30 x 32 x 128 x 128 f32 = 63 MB.

## Plan

1. Formats: IQ3_S and IQ4_NL decode (quant.h, tables); two-shard loading; the n-gram table stays memory-mapped.
2. Reference dumps from llama.cpp (CPU) per layer for a fixed prompt.
3. First engine (`src/qwen4/`): a straightforward GPU forward, matched against the dumps layer by layer.
4. Offload (experts in RAM, hot-expert cache), decode command graphs, then specialised kernels.
5. Prompt path (chunked DeltaNet, QSA with the indexer).
6. MTP drafting through the server's speculative loop.
7. Server / C API: the architecture picks the engine.

## Install and recipes (2026-12-04)

`./install.sh --model qwen4 [--card ID] [--setup q2|q4]` (`--model qwen4 --list-cards` shows the table). The recipes
are in [cards-qwen4.tsv](../cards-qwen4.tsv) (card detection and chips still come from cards.tsv). The installer
downloads both files of the quant from `unsloth/Qwen4-35B-A3B-GGUF/UD-<quant>/` (the second, the 11.5 GB n-gram table,
is byte-identical across quants: an existing copy is reflinked or hard-linked instead), leaves `ARCANGEL_ASSETS`
unset (the server builds the tokenizer and template from the GGUF), turns DFlash2 off (MTP drafting instead) and, in
Docker, builds the image from the checkout and sets `XDG_CACHE_HOME=/tmp` for the generated assets.

Sizing: the fused path (decode, checks of up to 4 tokens) is the default (`Q4_FAST=0`: the per-op path). Every token
of context costs VRAM taken from the hot-expert cache (52 MB a slot with Q2, 82 MB with Q4): K/V rows of the 11
attention layers (including the MTP block) plus the pooled indexer keys, ~24.6 KB with f16 K/V, ~13.9 KB with 8-bit,
~8 KB with 4-bit (`--kv-bits`, `Q4_KV=16|8|4`; rows of 256 with a f16 scale per 32 values). B580 Q2 at 96k: 95 slots
f16, 115 8-bit, 126 4-bit (measured; 126 at 32k f16). Through the server at 96k: f16 79.7 / 89.6 / 121.1 tok/s (short /
code / edit), 8-bit 82.3 / 100.3 / 134.3; 32k f16 88.7 / 100.6 / 143.9. Attention costs the same in every format
(~1.3 ms a token at 3.8k). Accuracy (mean KL against llama.cpp, 30 steps / 3.9k prompt): f16 0.013 / 0.016, 8-bit
0.015 / 0.016, 4-bit 0.016 / 0.033. The recipes use 8-bit where the card keeps ~100+ slots with it, 4-bit where not.
The device-managed cache works from 16 slots (misses beyond the free slots read host memory directly). Performance notes:
[PERF.md](../PERF.md#qwen4-35b-a3b-2026-12-04-b580).

UD-Q4_K_XL formats: experts Q4_K / Q5_K (gate, up), Q5_K / Q6_K (down), read raw from pinned memory; dense Q8_0
(Q8_0R), shared expert Q8_0, MTP block Q5_K, head Q6_K (Q6_KP).

## Status (2026-12-05, overnight work)

Engine (`src/qwen4.{h,cpp}`, separate from the Inkling engines; Inkling unchanged: test-forward MATCH, 84.5 tok/s):
- Decode: dense weights repacked (Q8_0R / Q4_KR / Q5_KR / Q6_KR via `load_weight`, lossless) and read with int8
  (DP4A) kernels; experts (IQ3_XXS / IQ3_S / IQ4_XS, MTP Q4_K) in pinned host memory with a per-layer hot-expert
  cache in VRAM (top-used experts, refreshed every 16 tokens), misses staged by DMA. ~44 tok/s at short context,
  ~40 at 2-4k (split-K GQA attention).
- QSA indexer (raw keys, pooled blocks, top 512 blocks + tail) beyond 2051 tokens; checked against llama.cpp at 3.9k.
- Prompt: batched path (chunks of Q4_CHUNK, default 512; 2048 measured best): oneMKL GEMMs for the dense weights
  (dequantised to f16 / bf16 for BF16), int8 XMX for the experts (grouped per expert, next layer's uncached
  experts streamed on a copy queue while this layer runs), parallel host n-gram rows read one chunk ahead,
  staged DeltaNet recurrence. ~1360-1500 tok/s at 4k (chunk 2048).
- MTP drafting: MTP block over the prompt (its KV), greedy drafts, verify with per-token DeltaNet / conv / PLE
  snapshots, commit(keep). k=1: 83% acceptance, ~52 tok/s vs ~38 plain at 1k context.
- Accuracy vs llama.cpp (CPU, same GGUF): 30 decode steps mean KL ~0.013, same top token except near-ties; 3.9k
  context ~0.016.

Tools: `bench-qwen4 MODEL N_DECODE N_PROMPT` (env: Q4_CHUNK, Q4_PROF, Q4_PROF2, Q4_SPEC=k with Q4_PROMPT_TOKENS),
`test-qwen4 MODEL REF_DIR N` (Q4_BATCH=1: batched prompt).

## Status (2026-12-04)

Done:
- Model downloaded: `~/.local/share/llama.cpp/models/Qwen4-35B-A3B/` (both UD-Q2_K_XL shards).
- IQ3_S and IQ4_NL formats (quant.h decode32f, quant_tables.h iq3s_grid, gguf_file type_info): `test-dequant` on
  shard 1 matches ggml bit for bit for every format the model uses. Inkling unchanged (test-forward MATCH, 84.6 tok/s).
- llama.cpp reference at the Qwen4 merge commit, CPU-only build: `~/.local/src/llama.cpp-qwen4/build-cpu`.
  `build-q4ref/` (ArcAngel with INK_LLAMA_TESTS against it) has `test-dequant` and `ref-dump`.
- Reference dump (`ref-dump MODEL OUT_DIR "prompt" N [--only ...]` from `build-q4ref/`): prompt "The quick brown fox jumps
  over the lazy dog. In 1969, Apollo 11 landed on the Moon, and Neil Armstrong said", 30 tokens, 3 greedy steps
  (next 11, 328, 4639, 579). Tensor names: hc_init, hc_norm-L, hc_gate-L, hc_mixed-L, hc_inject-L, hc_combine-L,
  ple_*-1, linear_attn_qkvz-L, conv_output_silu-L, q/k/v_conv_predelta-L, gate-L, beta_sigmoid-L, attn_output-L,
  final_output-L, linear_attn_out-L, Qcur/Kcur/Vcur-L, indexer_*-L, attn_pregate-L, ffn_moe_*-L, ffn_shexp_gated-L,
  ffn_out-L, l_last-L, h_nextn, result_norm, result_output.

Facts checked in the reference source:
- RoPE for text = NeoX rotation of the first 64 dims (pairs i, i + 32), theta = pos * 1e7^(-2i/64); the rest passes
  through. Same for the indexer's 128-dim q and pooled keys.
- DeltaNet value head h uses key head h % 16 (not h / 2).
- Up to 2048 + 3 context tokens the indexer keeps every cell: QSA = dense causal attention there.
- CpuExperts only handles NVFP4R / Q8_0R: Qwen4's IQ3_XXS / IQ3_S / IQ4_XS experts need new CPU (or GPU) code.

Next: `src/qwen4.{h,cpp}` engine (dense weights on the GPU in their file formats, experts computed on the CPU from
the mapping for the first, correctness-only version; n-gram rows hashed and decoded on the host), a test comparing
each layer with the dump, then offload / speed work and MTP.

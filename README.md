# glint

[![build](https://github.com/Ron-warrior/glint/actions/workflows/build.yml/badge.svg)](https://github.com/Ron-warrior/glint/actions/workflows/build.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
[![Release](https://img.shields.io/github/v/release/Ron-warrior/glint?label=release)](https://github.com/Ron-warrior/glint/releases)

A from-scratch Rust inference engine and Android app for **Meta's Muse Glimmer 1.5 30B**,
built for the **Xiaomi Poco F6 (12 GB) / Redmi Turbo 3** (Snapdragon 8s Gen 3, UFS 4.0).
It keeps Meta's quantization-aware-trained INT4 weights, stores the text model in a
14.4 GB `.glint` file, and streams from flash the layers that do not fit in RAM.

**Download:** [glint-0.3.6.apk](https://github.com/Ron-warrior/glint/releases/download/v0.3.6/glint-0.3.6.apk)
is the latest release (v0.3.6). All releases are on the
[releases page](https://github.com/Ron-warrior/glint/releases).

The newest APK is on the [GitHub release](https://github.com/Ron-warrior/glint/releases/latest) of the newest `main` commit, and the version goes up on every push.

## Kits

This app adopts the shared [android-kit](https://github.com/Ron-warrior/android-kit) and [ai-wire](https://github.com/Ron-warrior/ai-wire), both pinned at the `v0.3.0` tag. The `Kit check` workflow calls android-kit's reusable check at `v0.3.0`.

## Status (v0.3.6)

**In the tree**

- `glint-core` engine: `.glint` container, Q4/INT8 kernels (NEON SDOT and i8mm SMMLA),
  layer streaming with an in-RAM residency plan, KV cache with session save/load,
  DFlash-2 speculative decoding plus an n-gram fallback, OpenCL GPU offload, and
  optional Hexagon NPU (QNN HTP) offload code for the Poco F6's v73 NPU (in `main`
  after the original v0.3.6 build; it may be in the rebuilt v0.3.6 APK but has not
  yet been run on a phone, see [docs/NPU.md](docs/NPU.md)).
- `glint` CLI and local OpenAI-compatible HTTP server: `convert`, `chat`, `serve`,
  `bench`, `plan`, `fetchplan`, `tune`, `diag`, `gputest`, `nputest`, `kbench`, `tokenize`,
  `logits`. Unit tests cover `glint-core` and the server (`cargo test --release
  -p glint-core -p glint`). `glint bench --json` prints one JSON object with the
  measured run, and `glint serve` accepts an optional bearer token (`--token` or
  `GLINT_TOKEN`) for `/v1/*` requests.
- Android app (Kotlin/Compose, minSdk 29, targetSdk 35): setup/download screen, chats
  with saved history, share a chat as Markdown through the Android share sheet,
  thinking levels, Home panels (speed test, RAM plan, phone setup, privacy),
  foreground engine service. Releases up to v0.3.6 are published APKs.
- Build scripts: `scripts/android-kit.sh` fetches the shared
  [`android-kit`](https://github.com/Ron-warrior/android-kit) at the `v0.3.0` tag
  (MIT licence); `scripts/apk-build.sh`
  wraps the kit's build script and keeps only glint's QNN staging and API 29
  defaults. Version, publish and signing-key decoding come from the kit. Local
  APK builds call the same kit scripts and take the version from
  `android/app/build.gradle.kts`; CI calls android-kit's reusable
  `android-release.yml` workflow at the same tag, which runs the kit's
  build script, decodes the signing key and verifies the APK and release
  readiness. Local and CI builds use the same signing environment variables.
- CI (`.github/workflows/build.yml`): one job builds and tests on Ubuntu arm64 and
  cross-compiles the engines (bionic for Android, static musl fallback); the second
  job calls android-kit's reusable workflow on Ubuntu x86_64 to build the APK with
  the engine from the `engine` artifact, verify its signature and check release
  readiness. CI requires the release signing secrets (`signing: required`).
  `release.yml` repeats the build on a `v*` tag (or manual dispatch) and a publish
  job replaces the signed APK on the GitHub release and refreshes its title and
  notes from `.github/release-notes/<tag>.md`.

**Not done, or limited**

- The vision encoder is not implemented and not run. The rebuilt v0.3.6 APK is
  built from `main` and may include the Rust NPU code, but it has no bundled
  Qualcomm QNN HTP runtime libraries, and the NPU path is still unvalidated. The
  Hexagon NPU path needs the proprietary Qualcomm QNN HTP runtime libraries,
  which are not in this
  repository: build the APK with `QNN_SDK_ROOT=...` (`scripts/stage-qnn.sh`) or
  point `GLINT_QNN_LIB` at `libQnnHtp.so`. Without them `glint diag` reports the
  NPU as unavailable and the engine stays on CPU/GPU. The NPU path has not run on
  a phone in this repository: `glint nputest`, `glint diag`, the app Speed test and
  the CPU-vs-NPU check against the `3e-3` threshold still need a Poco F6; see
  [docs/NPU.md](docs/NPU.md).
- Release APKs are signed by CI with a private key kept outside the repository, only
  in GitHub Actions secrets. The signing key changed in v0.3.5: builds up to v0.3.4
  were signed with a key that was public in the repository and must not be trusted,
  and users with an old build must uninstall it first. The app is still for
  sideloading only and is not Play-ready; see [SECURITY.md](SECURITY.md).
- `glint serve` has optional authentication, off by default: set `--token <value>` or
  `GLINT_TOKEN` to require `Authorization: Bearer <value>` on `/v1/*` requests.
  Without a token it stays open, as before. It binds `127.0.0.1` by default; do not
  expose it with `--host` on an untrusted network. There is no TLS or rate limiting.
- No speedup, benchmark or model-quality number is measured or published yet. See
  [Not measured yet](#not-measured-yet) and [docs/BENCHMARKS.md](docs/BENCHMARKS.md)
  (commands and an empty results table).
- Only the Poco F6 / Redmi Turbo 3 target is described here. Other phones, Android
  versions and HyperOS versions are untested.

## Verified numbers

| Item | Value | Source |
| --- | --- | --- |
| Model size | ~29.6B parameters including the ~1.8B vision encoder; the text decoder is ~27.9B by the config shapes | Meta model card; `config.json` |
| Text `.glint` file | 14,364,686,336 bytes (14.365 GB) | `glint fetchplan` on the HF index and shard headers |
| One decoder layer | 249,573,376 bytes (249.6 MB), 52 layers | same |
| Embedding / LM head | 693,428,736 bytes (693.4 MB) each | same |
| HF weight files | 4 shards, 16,048,785,913 bytes total (16.05 GB) including the 1.655 GB vision shard 4; `fetchplan` and the app use only shards 1–3 | Hugging Face API (`?blobs=true`) |
| Model architecture | 52 layers (39 sliding-window 2048 with RoPE, 13 global NoPE), 32 query / 2 KV heads, head_dim 128, vocab 202048, hidden 6656, intermediate 19968, QK scale 3.87, output multiplier 0.196116, softcap 20, RMS eps 1e-5, post-norm eps 1e-8 | HF `config.json` |
| Sampler defaults | temperature 1.0, top_p 0.95, top_k 64 | `sampler.rs`, HF `generation_config.json` |
| Drafter | `meta-models/Muse-Glimmer-1.5-30B-INT4-assistant`, `model.safetensors` 1,750,416,504 bytes (1.75 GB); 5 layers (DFlash2DraftModel, hidden 6656), block size 16, mask token 201818, taps at layers 1/13/25/37/49, conv kernel 2 / group 16, selector rank 256 / top-k 16, fractional Q4 group 256 | Hugging Face API and `config.json` |
| Tokenizer | `tokenizer.json` 28,129,897 bytes (28.1 MB), separate from the model file | Hugging Face API |
| Engine defaults | `--ctx 32768`, `--ring 2`, `--draft 15`, `--effort high`; auto RAM budget keeps 2.5 GB free | `crates/glint/src/main.rs`, `diag.rs` |

How the container numbers were produced:

```sh
# meta dir holds config.json, model.safetensors.index.json and <shard>.header
# (the first 8 bytes of each shard + its safetensors JSON header, as the app stores them)
glint fetchplan <meta dir> out.glint | python3 -c "import sys,json; r=[json.loads(l) for l in sys.stdin]; print(len(r), sum(x['end']-x['start'] for x in r))"
# 1463 14364686336

curl -s 'https://huggingface.co/api/models/meta-models/Muse-Glimmer-1.5-30B-INT4?blobs=true' \
  | python3 -c "import json,sys; d=json.load(sys.stdin); print(d['cardData']['license'], sum(x['size'] for x in d['siblings']))"
```

Both model repositories are public and not gated at the time of writing.

## How it works

1. **Trained weights, no re-quantization.** The `.glint` container copies Meta's packed
   INT4 codes, fp16 scales and fp16 fractional offsets byte for byte
   (`fractional_q4`, group 256); nothing is re-quantized during conversion. Activations
   are dynamic per-token INT8 as in training. The global-layer KV cache uses fractional
   Q4 group 32; sliding-window layers keep bf16.
2. **Integer kernels.** `y = xs·Σg s·(Σ q·xq + off·Σ xq)`: the inner sum is integer
   math, accumulated in fp32. The arm64 build uses NEON SDOT (ARMv8.2) and SMMLA (i8mm)
   for multi-token passes when the CPU reports i8mm at runtime (`GLINT_NO_I8MM=1`
   disables it). `q4::tests::kernel_matches_reference` checks the kernel against a
   scalar fp32 reference (tolerance `1e-4` relative, `cargo test --release -p glint-core`).
   No SMMLA-vs-SDOT speedup number is measured or recorded in this repository.
3. **Layer streaming.** Each decoder layer is one 64 KiB-aligned region in the `.glint`
   file. The planner reserves the LM head (read twice per pass, if the budget allows),
   the stream buffers (`--ring`, at least 2) and then pins as many complete layers as
   fit, spread evenly over the stack. The remaining layers are streamed from flash on
   every pass through the ring, using O_DIRECT preads (8 lanes × 2 MB chunks by
   default; falls back to buffered reads if O_DIRECT fails). Read threads are pinned to
   the little cores and compute threads to the big cores (on the 8s Gen 3: X4 +
   4× A720). The auto budget is `MemAvailable − 2.5 GB` minus the drafter, but never
   below the LM head + two layer buffers, so a phone with very little free RAM can
   exceed the reserve rather than fail to load. `--budget-gb` fixes the budget
   (weights + drafter) and skips the automatic clamp.
4. **DFlash-2 speculative decoding.** Meta's 5-layer DFlash-2 draft model proposes up
   to 15 tokens per pass (block size 16: one anchor and 15 mask tokens), conditioned on
   the target's raw embeddings and hidden states from layers 1, 13, 25, 37 and 49.
   The target model verifies all 16 positions in one forward pass. With greedy
   sampling, a draft token is accepted only if it equals the target's choice; with
   temperature > 0, rejection sampling against the target distribution (residual
   fallback) keeps the output distribution the same as plain sampling. The engine
   reports `accepted`/`drafted` counts in its stats. If the drafter is absent or fails
   to load, the engine falls back to n-gram lookup drafting (`--draft 0` or
   `--drafter none` disables drafting). No speedup number is measured or recorded here.
5. **Tuning, GPU, NPU and thermal/watchdog behaviour.** `glint tune <model>` or the app's
   **Speed test** measures flash reads (direct vs buffered, 4–16 lanes, 1–8 MB chunks),
   compute thread counts, Adreno GPU shares and Hexagon NPU shares, then writes
   `glint-tune.json` next to the model. The app's speed test also applies threads and
   the chosen accelerator live, rebuilds the RAM plan to the new budget (and keeps the
   old plan if swap grows by more than 0.15 GB), times a 48-token reply with thinking
   off, and deletes that temporary session. The GPU path loads OpenCL at runtime, keeps
   weights in fine-grained shared memory and splits multi-token matmul rows between GPU
   and big cores; it is only enabled when tuning stored a positive GPU share after a
   CPU-vs-GPU check passed (max relative error must stay below `1e-4`). The NPU path
   loads Qualcomm QNN HTP at runtime (`libQnnHtp.so`, bundled from the QNN SDK or set
   with `GLINT_QNN_LIB`) and, for shapes with 2–16 tokens, `k` a multiple of 256 and at
   most 100,000 rows, gives up to the chosen share of multi-token matmul output rows to
   the NPU and keeps the rest on the CPU (the NPU takes the tail rows, rounded down to a
   multiple of 64; a share of 0.999 or more takes all rows). The NPU execute is
   synchronous, so the NPU rows finish before the CPU rows start; they do not run in
   parallel. Each 256-column group becomes a
   symmetric INT4 (unpacked int8, bitwidth 4) per-channel MatMul with updateable
   static weights; Meta's fractional fp16 offset is applied exactly by an fp32 CPU
   correction `(8 + off) * s * sum(xq)`, and up to four fp16 partial sums per matrix
   are summed on the CPU in fp32. Graph shapes are built once and weights stream into
   them with `QnnTensor_updateGraphTensors` followed by `QnnGraph_finalize`. The LM
   head (202,048 rows) and single-token decode stay on the CPU. Tuning only stores a
   positive NPU share after the CPU-vs-NPU check (max relative error must stay below
   `3e-3`, because HTP matrix outputs are fp16), the split timing ran every expected
   NPU matmul with no QNN error, and the speed comparisons passed; the
   speed test compares the NPU, GPU and CPU estimates and enables one accelerator at a
   time. A graph that fails to build is marked failed for that shape. A failed QNN
   weight update or execute disables the NPU path for the rest of the run; those rows
   run on the CPU (the GPU is off while the NPU is on). This NPU path has not been run
   on a phone in this repository and has no measured speed or accuracy result; see
   [docs/NPU.md](docs/NPU.md) for what is proven and what needs the phone. The bionic
   Android build is the one that can load the vendor OpenCL driver and bundled QNN
   libraries; the static
   musl build is the fallback for Termux / adb shell. A watchdog checks swapped memory
   every 15 s and lowers the RAM plan by the swapped amount + 0.5 GB (down to the
   minimum plan) when it exceeds 0.25 GB. Neither accelerator is used unless the speed
   test or `--gpu` / `--npu` turns it on.
6. **Chat format, cache reuse and sessions.** `chat.rs` implements the text chat
   template from the model repository (text chats without tools), including the
   `to=self` reasoning channel. Reasoning effort is written into the system prompt as a
   reasoning strength value (low 8, medium 32, high 256, xhigh 512; default high).
   Thinking `off` is not a model setting: glint maps it to low strength and pre-fills
   the answer header to skip the reasoning channel, so hard questions can get weaker
   answers. Multi-turn chats reuse the cached prefix; the app sends earlier reasoning
   back as `reasoning_content` so the previous reply's tokens are reused exactly.
   Each chat's KV cache is parked under the sessions directory (CLI default: `<model
   dir>/sessions/`; the app uses its private `sessions/` directory), keeping the 8 most
   recently used chats on disk. The app passes `glint_session=<chat id>` and calls
   `/v1/forget` when a chat is deleted.
7. **Local API.** `glint serve` exposes `POST /v1/chat/completions` (streaming SSE and
   non-streaming), `GET /v1/models`, `GET /health`, `GET /v1/status`, `GET /v1/diag`,
   `POST /v1/tune`, `POST /v1/cancel` and `POST /v1/forget`, bound to
   `127.0.0.1:8377` by default. Authentication is optional and off by default: when
   `--token <value>` (or the `GLINT_TOKEN` environment variable, which `--token`
   overrides) is set, every `/v1/*` request must send
   `Authorization: Bearer <value>`. A missing or wrong token gets HTTP 401 with an
   OpenAI-shaped JSON error (`error.type` = `invalid_request_error`, `error.code` =
   `invalid_api_key`). `/health` stays open, and with no token set the behaviour and
   the default `127.0.0.1` bind are unchanged. Chat requests accept
   `stop` (one string or an array; generation stops at the first match and the stop
   text is cut from the answer, never from the reasoning text),
   `max_completion_tokens` as an alias for `max_tokens`, `reasoning_effort`,
   `temperature` and `top_p`. Usage includes `total_tokens`, and `finish_reason`
   is `length` at the token limit and `stop` otherwise. The request parser, stop
   handling and token authentication have unit tests (`cargo test --release -p glint`).
   The shared wire layer (messages, stops, stop filter, finish reason, usage, SSE
   decoder) comes from [`ai-wire`](https://github.com/Ron-warrior/ai-wire) at the
   `v0.3.0` tag, which rusk uses too.

Environment overrides used by the code: `GLINT_TOKEN` (bearer token for
`glint serve`; `--token` overrides it), `GLINT_NO_I8MM=1`, `GLINT_NO_DIRECT=1`,
`GLINT_IO_PAR`, `GLINT_CHUNK_MB`, `GLINT_DEBUG=1`, `GLINT_FIXED_SEED=1` (with
`--seed N` for repeatable sampling), `GLINT_TEXT` for `glint logits`,
`GLINT_QNN_LIB` (path to `libQnnHtp.so` or its folder: a value ending in `.so` or
containing `.so.` is used as the file, any other value gets `/libQnnHtp.so` added; tried
first, and the default search list is still tried if it cannot be loaded),
`GLINT_QNN_LIB_DIR` (folder that holds `libQnnHtp.so`, tried after `GLINT_QNN_LIB` and
before the default search list), `GLINT_NO_NPU=1` and `GLINT_NPU_DEBUG=1`.

## Layout

- `crates/glint-core/src/` — engine: `format.rs` (`.glint` container, `fetchplan`),
  `store.rs` (residency plan, streaming), `model.rs` (forward pass, KV cache),
  `q4.rs` (kernels), `engine.rs` (generation, sessions), `draft.rs` (DFlash-2 drafter
  and n-gram fallback), `gpu.rs` (OpenCL), `npu.rs` (QNN HTP Hexagon NPU),
  `diag.rs` (tuner and system report),
  `chat.rs`, `tokenizer.rs`, `sampler.rs`, `config.rs`, `num.rs`, `pool.rs`,
  `cpu.rs`, `mmap.rs`, `safetensors.rs`.
- `crates/glint/src/` — `main.rs` (CLI) and `server.rs` (local HTTP server).
- `android/` — Kotlin/Compose app: setup, chat, Home and Phone setup screens, engine
  foreground service, model downloader, HTTP client, chat store.
- `scripts/` — `android-kit.sh` (tag-pinned fetch wrapper for android-kit),
  `apk-build.sh` (glint wrapper around the kit's build script), `stage-qnn.sh` to
  bundle the proprietary Qualcomm QNN HTP libraries when `QNN_SDK_ROOT` is set,
  and `selftest.sh`.
- `docs/BENCHMARKS.md` — commands to measure speed on a Poco F6 and an empty results
  table. [docs/NPU.md](docs/NPU.md) — Hexagon NPU (QNN HTP) libraries, build steps,
  and the phone commands (`nputest`, `diag`, Speed test, CPU-vs-NPU check).
- `tools/reference.py` — independent NumPy reference for the text forward pass.
- `.github/workflows/` — `build.yml` (engines + APK via android-kit's reusable
  `android-release.yml` workflow; signs with the release key from repository
  secrets), `release.yml` (tests, engines and signed APK via the reusable workflow
  on a `v*` tag or manual dispatch, then a publish job creates or updates the GitHub
  release with `glint-<version>.apk` through `scripts/android-kit.sh apk-publish.sh`
  and notes from `.github/release-notes/<tag>.md`), `publish.yml` (manual fallback
  that can sync a source tarball/tag and upload an APK by URL with a SHA-256 check),
  and `.github/release-notes/` (release notes templates with `@APK_SIZE@` and
  `@APK_SHA256@` placeholders filled by `release.yml`). The reusable workflow decodes
  the signing secret with android-kit's `keystore-from-env.sh`.

## Requirements and build

### Engine and CLI

- Rust stable (edition 2021; CI uses `dtolnay/rust-toolchain@stable`; no fixed MSRV is
  tested). The workspace builds on Linux x86_64 and arm64. The tuned NEON kernels
  target arm64; on x86_64 the workspace builds and tests with the portable fallback.
- Rust dependencies: `serde_json`, `fancy-regex`, `libc` and `ai-wire` (git tag
`v0.3.0`; see `crates/glint/Cargo.toml` and `Cargo.lock`).

```sh
cargo test --release -p glint-core -p glint
cargo build --release --workspace          # binary: target/release/glint
```

### Model download and conversion (CLI)

The text repo is 16.05 GB as Meta ships it (including the vision shard); glint needs
only the text weights and the tokenizer.

```sh
huggingface-cli download meta-models/Muse-Glimmer-1.5-30B-INT4 \
  --local-dir Muse-Glimmer-1.5-30B-INT4

mkdir -p model
target/release/glint convert Muse-Glimmer-1.5-30B-INT4 model/glimmer-1.5-30b.glint
# convert copies tokenizer.json next to the .glint file

# Optional: Meta's DFlash-2 drafter (1.75 GB). The CLI auto-loads it from
# <model dir>/assistant if that directory contains model.safetensors.
huggingface-cli download meta-models/Muse-Glimmer-1.5-30B-INT4-assistant \
  config.json model.safetensors --local-dir model/assistant

target/release/glint chat  model/glimmer-1.5-30b.glint --effort high
target/release/glint serve model/glimmer-1.5-30b.glint --port 8377
target/release/glint plan  model/glimmer-1.5-30b.glint --budget-gb 7.5
```

No Hugging Face token is needed (both repositories are public and not gated at the time
of writing). `--drafter <dir|none>` selects or disables the drafter; `--draft 0`
disables speculation. Run `glint` with no arguments for the full command and option
list. Disk space for the converted model plus tokenizer: about 14.4 GB.

### Android app

A local APK build needs JDK 17, Android SDK platform 35 (and build-tools), Android NDK
r27c, Rust targets `aarch64-linux-android` and `aarch64-unknown-linux-musl`, and Gradle
8.11.1. **The repository has no Gradle wrapper**: install Gradle 8.11.1 yourself, or
generate and commit one with `gradle wrapper --gradle-version 8.11.1` (the scripts use
`./gradlew` when it exists and `gradle` otherwise). The shared
[`android-kit`](https://github.com/Ron-warrior/android-kit) is fetched at the
`v0.3.0` tag (MIT licence) through
`scripts/android-kit.sh`; its build script does the engine and APK steps, and
`scripts/apk-build.sh` adds glint's API 29 default and QNN staging. Local builds
use those wrappers; CI calls android-kit's reusable `android-release.yml`
workflow at the same tag (with Gradle 8.11.1), which runs the kit's build
script with glint's API 29 default and engine name.

```sh
rustup target add aarch64-linux-android aarch64-unknown-linux-musl

# Tool locations: JAVA_HOME, ANDROID_HOME and ANDROID_NDK_HOME must point at JDK 17,
# the Android SDK and NDK r27c. The scripts default to /tmp/tools/{jdk,android-sdk,ndk}.
# Run `bash scripts/apk-build.sh --help` for all options.

# Debug APK, with the bionic engine built by NDK clang for API 29 and copied into
# jniLibs as libglint.so (the app execs it under that name):
bash scripts/apk-build.sh --app glint --mode debug --rust-bin glint --api 29

# Release APK: same script, same version, same signing inputs as CI.
# Without GLINT_KEYSTORE_* variables this is debug-signed; see Signing.
bash scripts/apk-build.sh --app glint --mode release --rust-bin glint --api 29

# The script copies the APK to dist/ with the version read from
# android/app/build.gradle.kts, and writes a .sha256 file next to it.
# bash scripts/android-kit.sh version.sh name android/app/build.gradle.kts -> versionName
# bash scripts/android-kit.sh version.sh code android/app/build.gradle.kts -> versionCode

# To package an engine binary that is already built (this is what CI does with
# the engine from the 'engine' job), pass --engine instead of --rust-bin:
bash scripts/apk-build.sh --app glint --mode release --engine dist/glint-android

# Optional: bundle the Hexagon NPU runtime (proprietary QNN SDK, not in the repo).
# The SDK must contain lib/aarch64-android/libQnnHtp.so, libQnnHtpPrepare.so and
# libQnnHtpV73Stub.so plus lib/hexagon-v73/unsigned/libQnnHtpV73Skel.so;
# stage-qnn.sh fails if any is missing and also copies libc++_shared.so from the NDK
# when it finds it. A plain Gradle build with QNN_SDK_ROOT set packages the same
# libraries (and libc++_shared.so when it finds it) when QNN_SDK_ROOT is the SDK
# version folder or a folder that holds exactly one version folder; an incomplete or
# ambiguous SDK logs a warning and builds without QNN. Without QNN_SDK_ROOT the APK
# stays on CPU/GPU. See docs/NPU.md.
QNN_SDK_ROOT=/path/to/qairt bash scripts/apk-build.sh --app glint --mode release --rust-bin glint --api 29

# Optional static musl engine for Termux / adb shell:
cargo build --release --target aarch64-unknown-linux-musl

# Publish an APK to a GitHub release as glint-<version>.apk (needs gh).
# Omit --update-existing for a new release; it replaces an existing asset/notes.
bash scripts/android-kit.sh apk-publish.sh --app glint --version 0.3.6 --tag v0.3.6 --file dist/glint-0.3.6.apk --update-existing
```

Signing environment variables for `scripts/apk-build.sh --mode release` (read by
`android/app/build.gradle.kts`):

| Variable | Meaning |
| --- | --- |
| `GLINT_KEYSTORE_FILE` | Path to the PKCS12 release keystore outside the repository (required for a release-signed APK) |
| `GLINT_KEYSTORE_PASSWORD` | Keystore password (required) |
| `GLINT_KEY_ALIAS` | Key alias (optional, default `glint`) |
| `GLINT_KEY_PASSWORD` | Key password (required) |

CI does the same in two jobs: `engine` on `ubuntu-24.04-arm` (tests, bionic engine,
musl engine) uploads artifact `engine` (`glint-android`, `glint-musl`), and the `apk`
job calls android-kit's reusable `android-release.yml` workflow on `ubuntu-latest`
(x86_64, because AGP needs a host `aapt2`; it runs the kit's `apk-build.sh` with
`--engine` from the artifact, API 29 and engine name `glint`). The reusable workflow
uploads artifact `glint-apk` (the APK and its `.sha256`), and `release.yml`'s publish
job attaches the APK to the release.

### Signing

Release APKs from v0.3.5 on are signed with an RSA 4096-bit key (alias `glint`;
self-signed certificate `CN=Glint, OU=Android, O=Glint, C=US`, valid until
2056-12-22; SHA-256 fingerprint
`9A:06:30:2F:72:0B:AA:40:F7:A7:F5:54:B9:D1:16:90:17:8B:C9:18:2B:1B:56:F9:2E:19:54:A1:91:8F:3A:33`).
Release assets are named `glint-<version>.apk` from v0.3.6 on; v0.3.5 and earlier used
`glint-<version>-release.apk`.
The keystore and its passwords are not in this repository or its git history.
They live only as GitHub Actions repository secrets on `Ron-warrior/glint`:
`GLINT_KEYSTORE_BASE64` (base64 of the PKCS12 keystore), `GLINT_KEYSTORE_PASSWORD`,
`GLINT_KEY_ALIAS` and `GLINT_KEY_PASSWORD`.

CI calls android-kit's reusable `android-release.yml` workflow, which decodes
`GLINT_KEYSTORE_BASE64` to a temporary file outside the repository with
android-kit's `keystore-from-env.sh` (through `scripts/android-kit.sh`) and exports
`GLINT_KEYSTORE_FILE`, `GLINT_KEYSTORE_PASSWORD`, `GLINT_KEY_ALIAS` and
`GLINT_KEY_PASSWORD` to the kit's `apk-build.sh` (and Gradle). The workflow builds
the release APK and verifies its signature and expected signer certificate with
`apksigner verify --print-certs` / `apk-verify.sh` before uploading it. Both
`build.yml` and `release.yml` set `signing: required`, so a run fails if the
signing secrets are missing. The decoded keystore is removed at the end of the
job.
When the variables are missing (local build, fork without secrets), the release build
type falls back to debug signing. To sign a local release build, export the variables
in the table above (`GLINT_KEY_ALIAS` is optional and defaults to `glint`), point
`GLINT_KEYSTORE_FILE` at a keystore outside the repository, and run
`bash scripts/apk-build.sh --app glint --mode release --rust-bin glint --api 29`. The
release APK is still for sideloading only and is **not Play-ready**.

The old keystore `android/keystore/glint-release.p12` and its password were public
in this repository up to v0.3.4 and were removed from the working tree and from all
branches and tags (rewritten history, force-pushed). Removing it does not revoke the
old key (certificate SHA-256
`D9:E7:0D:DC:91:07:A5:25:E6:67:02:46:E8:93:5A:59:12:92:21:7B:BD:F6:00:7C:92:86:67:EC:CB:B7:E4:0D`):
APKs up to v0.3.4 must not be trusted or installed. Android cannot update an app
across a signing-key change, so anyone with an old build must uninstall it before
installing v0.3.5 or later (uninstalling also deletes the app's private data,
including a downloaded model). A later key rotation follows the same steps: new key
outside the repo, update the four secrets, bump the version, and state in the release
notes that the key changed. See [SECURITY.md](SECURITY.md).

`release.yml` builds the tests, both engines and the signed APK on a `v*` tag push
(or manual dispatch, which builds the dispatched ref and publishes to the `tag`
input), verifies the signature, computes the APK size and SHA-256, fills them into
`.github/release-notes/<tag>.md` if that file exists, creates the release if it is
missing (or updates its title and notes when it already exists) and publishes the
APK as `glint-<version>.apk` through `scripts/android-kit.sh apk-publish.sh`. `publish.yml` remains as a manual fallback that can sync a
source tarball and tag and upload a locally built APK by URL after checking its
SHA-256.

### On the phone

- Target: Poco F6 (12 GB) / Redmi Turbo 3 with HyperOS. Keep about **17 GB free**
  (14.37 GB model + 1.75 GB drafter + 28 MB tokenizer + metadata).
- Install the APK. The setup screen downloads Muse Glimmer 1.5 from Hugging Face with
  HTTP Range requests straight into the final `.glint` file (no full shards on disk),
  records finished ranges so it can resume, skips vision tensors, then downloads the
  1.75 GB drafter and checks its exact byte size (`1,750,416,504`) and `config.json`.
  If the model already exists, tapping download installs the drafter.
- ADB alternative: push `glimmer-1.5-30b.glint`, `tokenizer.json` and the drafter
  directory as `assistant/` (with `config.json` and `model.safetensors`) into the
  app's external files directory (`/sdcard/Android/data/ai.glint.app/files/`).
- The app runs the engine as a foreground service (notification channel "Glint
  engine"; the engine binary is packaged as `libglint.so` so Android extracts it to
  `nativeLibraryDir` and the service can execute it). The engine listens on
  `127.0.0.1:8377`; the app talks to it over HTTP. The app starts the engine
  without `--token`, so its local server stays open on `127.0.0.1` only.
- Chat screen: saved chats in the drawer (delete with long-press), long-press a user
  message to edit or copy, long-press a reply to copy or regenerate, thinking levels
  off/low/medium/high/xhigh, keep-screen-on (default on), streaming answer with a
  thinking card and per-reply stats.
- Home screen: model/engine status, Speed test (same tuner as `glint tune`, plus the
  live plan/timed reply), Memory plan, RAM-for-weights slider (0 = Auto, up to 9 GB,
  applied by restarting the engine), Speed (last reply), Phone setup, Keep screen on
  and Privacy panels.
- Phone setup panel (shown for Xiaomi/POCO/Redmi brands too): battery "No
  restrictions", Autostart, Game Turbo, Performance mode shortcuts, thermal status and
  headroom; it warns when Memory extension (swap on flash) is detected and when the
  engine's memory was swapped out. The HyperOS settings screens can move between
  versions; each shortcut falls back to app details or Settings.

### Python reference tool

`tools/reference.py` is an independent NumPy implementation of the text forward pass
that reads Meta's INT4 safetensors directly (not the `.glint` file). It needs
**Python 3 and NumPy** (`pip install numpy`); the repository has no `requirements.txt`.
It also needs the downloaded Hugging Face repo directory, and it is slow and
memory-hungry compared with the Rust engine.

```sh
python3 tools/reference.py Muse-Glimmer-1.5-30B-INT4 128000,1234
# prints top-5 logits per position; REF_LAYERS=N stops after N layers
GLINT_TEXT="The capital of France is" target/release/glint logits model/glimmer-1.5-30b.glint
```

## Not measured yet

**No speedup, benchmark or model-quality number is measured or published yet.**
The table in [docs/BENCHMARKS.md](docs/BENCHMARKS.md) is empty on purpose until real
numbers are measured on a phone.

- **Speed:** no tokens/s, prefill speed, drafter acceptance/speedup, GPU-share gain
  or NPU-share gain is recorded in this repository, on the Poco F6 or any other
  phone.
  [docs/BENCHMARKS.md](docs/BENCHMARKS.md) gives the exact commands: the app's Speed
  test, `glint bench <model> --json` (one JSON object with prefill and decode
  tokens/s, accepted/drafted counts, streaming read speed, plan numbers, thread
  counts and configuration) and a 1280-token prompt through `glint serve`.
  `glint tune <model>` is the command-line tuner behind the app's Speed test.
- **Accuracy:** no full-model perplexity, task score or stored full-model comparison
  against `tools/reference.py` or a bf16 reference exists in this repository. The
  stored tests cover the Q4 kernel against a scalar fp32 reference, KV session
  round-trip, f16 conversion, QNN FFI layout and init gates against public QNN headers
  and mock interface tables, NPU weight staging + correction math, a mock-backend
  end-to-end NPU graph/weight-update/row-split test, diag/nputest failure rules, server
  request parsing, optional token auth and honest `/v1/status` NPU fields. The GPU and NPU checks in
  `glint_core::diag` compare the accelerator path with the CPU path and accept it
  only when the max relative error is below `1e-4` (GPU) or `3e-3` (NPU, because
  HTP matrix outputs are fp16). Those unit, layout and mock-backend tests ran on a
  CPU-only machine; neither accelerator check has run on a phone here.
- **Other devices:** only the Poco F6 / Redmi Turbo 3 (12 GB) is the stated target.
  Snapdragon kernels, GPU tuning, thermal throttling, battery use and HyperOS
  behaviour on other phones or versions are untested.
- **Vision and NPU:** image/video input is not supported. The Hexagon NPU path is
  in `main` (and may be in the rebuilt v0.3.6 APK, which is built from `main`) but
  has not been run on a phone in this repository. Its
  speed, full-model accuracy, thermal behaviour and the real CPU-vs-NPU error
  against the `3e-3` threshold are not measured; numbers stay out of the table
  until measured. See [docs/NPU.md](docs/NPU.md).
- **Security:** `glint serve` has optional bearer-token authentication (`--token` or
  `GLINT_TOKEN`), off by default, and no TLS or rate limiting. The token is sent in
  plain HTTP; use it only on localhost or a trusted network. The server binds
  `127.0.0.1` by default and has not been audited for exposure beyond localhost.

## Licence and weights

- **Code:** Apache-2.0 (see `LICENSE`). The build helpers fetched from
  [`android-kit`](https://github.com/Ron-warrior/android-kit) are MIT-licensed
  (see `scripts/LICENSE.android-kit`). Third-party Rust crates and AndroidX libraries
  keep their own licences (see `Cargo.lock` and `android/app/build.gradle.kts`).
- **Model weights are not in this repository.** Both Hugging Face repositories
  (`meta-models/Muse-Glimmer-1.5-30B-INT4` and
  `meta-models/Muse-Glimmer-1.5-30B-INT4-assistant`) are public, not gated, and list
  `license: apache-2.0` on Hugging Face at the time of writing. Both include
  `USAGE_POLICY.md`. Downloading or using the weights is governed by Meta's licence
  and usage policy in those repositories, not by glint's Apache-2.0 code licence. The
  `.glint` file contains rearranged bytes of Meta's weights and is not covered by this
  repository's code licence.
- **Tokenizer data** (`tokenizer.json`, 28.1 MB) is downloaded from the same Hugging
  Face repository and is not stored here.
- This repository does not redistribute the weights or the tokenizer.

# glint

[![build](https://github.com/Ron-warrior/glint/actions/workflows/build.yml/badge.svg)](https://github.com/Ron-warrior/glint/actions/workflows/build.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
[![Release](https://img.shields.io/github/v/release/Ron-warrior/glint?label=release)](https://github.com/Ron-warrior/glint/releases)

A from-scratch Rust inference engine and Android app for **Meta's Muse Glimmer 1.5 30B**,
built for the **Xiaomi Poco F6 (12 GB) / Redmi Turbo 3** (Snapdragon 8s Gen 3, UFS 4.0).

## The problem

Muse Glimmer 1.5 is a dense 29.6B model. Meta's quantization-aware-trained INT4 weights are
14.4 GB for the text model. Android lets one app hold roughly 7–8 GB of a 12 GB phone.

## The answer: keep the model exact, solve memory with engineering

1. **No re-quantization, ever.** glint reads Meta's packed INT4 codes, fp16 scales and fp16
   fractional offsets byte for byte (`fractional_q4`, group 256). Activations are quantized
   exactly as in training (dynamic per-token symmetric INT8, fp16 scale, RTNE). Global-layer
   KV cache uses the trained fractional-Q4 gs32 format; sliding-window layers stay bf16.
   This is the recipe the model was trained under, so quality is the trained model's.
2. **Integer kernels.** `y = xs·Σg s·(Σ q·xq + off·Σ xq)`: the inner sum is pure INT8×INT4
   SDOT on ARMv8.2, so the only rounding is fp32 accumulation, finer than the bf16 reference.
3. **Layer streaming.** The `.glint` file stores each decoder layer as one 64 KiB-aligned
   region (~260 MB). A planner pins as many layers as the RAM budget allows (spread evenly)
   plus the LM head; the rest are streamed from UFS with parallel O_DIRECT reads into a
   ring of buffers, staying ahead of compute and pre-loading the next pass while idle.
4. **Meta's DFlash-2 drafter, lossless.** Streaming makes a pass cost about the same for 1
   token or 16, so every pass verifies a 15-token block proposed in one shot by Meta's
   official 5-layer DFlash-2 drafter (exact QAT INT4, conditioned on the target's own hidden
   states from layers 1/13/25/37/49, with its dynamic conv and pairwise candidate selector).
   Rejection sampling against the drafter's selector distribution keeps the output
   distribution exactly the target's. Falls back to n-gram lookup if the drafter is absent.
5. **Tuned for the Snapdragon 8s Gen 3.** Compute threads pinned to the big cores
   (X4 + 4x A720), flash readers on the A520s, 8-deep 2 MiB reads for UFS 4.0, and i8mm
   SMMLA kernels (1.6x SDOT on 16-token verify passes).
6. **Cache reuse.** Multi-turn chats only process new tokens (the app sends reasoning back
   so the previous reply's exact tokens are reused), and each chat's cache is parked on
   disk when you switch chats (the 8 most recent are kept).

## Layout

- `crates/glint-core` — engine: `q4.rs` kernels, `model.rs` forward pass, `store.rs`
  residency + streaming, `engine.rs` generation + speculation, `tokenizer.rs` BPE,
  `chat.rs` Glimmer chat format, `format.rs` `.glint` container.
- `crates/glint` — CLI + OpenAI-compatible local server (`/v1/chat/completions`, SSE).
- `android/` — Kotlin/Compose app with a Hark-style chat UI; runs the engine as a
  foreground service and installs the model straight from Hugging Face.
- `tools/reference.py` — independent NumPy reference used to validate the forward pass.

## Use

```
glint convert Muse-Glimmer-1.5-30B-INT4/ glimmer-1.5-30b.glint   # on a PC (or let the app install)
glint chat glimmer-1.5-30b.glint --effort high
glint serve glimmer-1.5-30b.glint --port 8377      # drafter auto-loads from ./assistant/
```

On the phone: install the APK, tap **Download Muse Glimmer 1.5** (Wi-Fi, ~15 GB free). The
app fetches only the tensor byte ranges it needs into the final file, resumably.

ADB alternative: `adb push glimmer-1.5-30b.glint tokenizer.json /sdcard/Android/data/ai.glint.app/files/`

Build: GitHub Actions (`.github/workflows/build.yml`) produces the APK and the static
arm64 engine. Locally: `cargo build --release --target aarch64-unknown-linux-musl`.

## Poco F6 tuning (v3)

- **Speed test** (Home → Speed test, or `glint tune <model>`): measures flash reads
  (direct vs buffered, 4–16 lanes, 1–8 MB chunks), compute threads on the X4/A720/A520
  cores, and the Adreno 735 GPU, then writes `glint-tune.json` next to the model. It also
  times a short reply (tokens per pass, % waiting on storage, % drafting) and gives a
  copyable report.
- **Adreno GPU** (`gpu.rs`): OpenCL loaded at runtime. With the GPU on, weights live in
  fine-grained shared memory and each multi-token matmul is split by rows between the GPU
  and the big cores. The kernel is bit-exact with the CPU path (verified 0.0 error). It is
  only enabled when the speed test shows it makes a pass faster.
- **HyperOS**: setup panel for battery No restrictions, Autostart, Game Turbo and
  Performance mode. It warns when Memory extension (swap on flash) is on and when the
  engine's own memory was swapped out. The engine never loads more than the phone has
  free, the speed test applies a new RAM budget live, and a watchdog lowers the plan
  when Android swaps Glint out. It also shows thermal status and headroom.
- **NPU**: the 8s Gen 3 has a Hexagon v73. Qualcomm's toolkit can't represent Meta's fp16
  group offsets exactly, and HyperOS blocks unsigned NPU code from apps. The speed test
  reports whether the NPU is reachable, but it isn't used.
- The engine now ships as an Android (bionic) binary so it can load the vendor GPU driver.
  The static musl build remains for Termux/adb.

## App

Saved chats (drawer), long-press a message to edit/copy (or regenerate a reply), thinking
off/low/medium/high/xhigh, keep-screen-on (default on), and a Speed panel on Home showing
tokens per pass and how much time goes to storage vs drafting.

## Not yet

Image/video input (vision encoder). Thinking "off" is not an official Glimmer mode: it
pre-fills the answer header, so hard questions get noticeably weaker answers.

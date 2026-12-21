# glint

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
4. **Lossless speculative decoding.** Streaming makes a pass cost the same for 1 token or
   ~10, so each pass verifies up to 8 drafted tokens (n-gram lookup over the context, which
   hits hard on reasoning→answer copying and code). A draft is kept only if the model,
   sampling normally, produces exactly it — the output distribution is unchanged.
5. **Prefix reuse.** Multi-turn chats only process new tokens.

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
glint serve glimmer-1.5-30b.glint --port 8377
```

On the phone: install the APK, tap **Download Muse Glimmer 1.5** (Wi-Fi, ~15 GB free). The
app fetches only the tensor byte ranges it needs into the final file, resumably.

ADB alternative: `adb push glimmer-1.5-30b.glint tokenizer.json /sdcard/Android/data/ai.glint.app/files/`

Build: GitHub Actions (`.github/workflows/build.yml`) produces the APK and the static
arm64 engine. Locally: `cargo build --release --target aarch64-unknown-linux-musl`.

## Not yet

Image/video input (vision encoder), Meta's DFlash-2 drafter (glint's `Drafter` slot is
n-gram today), i8mm (SMMLA) kernels for prefill, persisted prompt cache.

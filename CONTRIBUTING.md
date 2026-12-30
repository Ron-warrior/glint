# Contributing

Issues and pull requests are welcome.

## What belongs here — and what does not

- **In the repo:** the engine (`crates/glint-core`), CLI/server (`crates/glint`),
  the Kotlin app (`android/`) and the NumPy reference (`tools/reference.py`).
- **Not in the repo:** model weights, the `.glint` file, the tokenizer data,
  `glint-tune.json` or any Hugging Face download. Keep changes to model-download
  logic in `ModelInstaller.kt`.

## Before you open a pull request

```sh
cargo test --release -p glint-core
cargo build --release --workspace
```

`cargo test` must pass. If you change a kernel or the forward pass, also state
which reference command you ran (`tools/reference.py`) and the measured error.

Android builds: CI (`.github/workflows/build.yml`) runs two jobs. `engine`
(Ubuntu arm64) runs the tests, cross-compiles the engine for `arm64-v8a`
(bionic, so it can load the vendor OpenCL driver) and builds the static musl
fallback; `apk` (Ubuntu x86_64) puts the bionic binary into `jniLibs` and builds
the APK. A local APK build needs Android SDK platform 35, JDK 17, NDK r27c and
Gradle 8.11.1 (`cd android && gradle assembleRelease`). The repository has no
Gradle wrapper: install Gradle 8.11.1 yourself, or generate and commit a wrapper
with `gradle wrapper --gradle-version 8.11.1`. The Rust targets
`aarch64-linux-android` and `aarch64-unknown-linux-musl` are needed for the
engines.

`tools/reference.py` needs Python 3 and NumPy (`pip install numpy`); the
repository has no `requirements.txt`.

## Ground rules

- One change per pull request; keep diffs small.
- Comments explain why, not what. Match the existing style in the file you touch.
- Every number in a README or commit message carries the command that produced
  it.
- Do not add new keystores or signing keys, and do not commit APKs, `.glint`
  files, `glint-tune.json`, built engines under `jniLibs`, or anything under
  `target/`. `android/keystore/glint-release.p12` is a known problem kept only
  so current installs can update; see `SECURITY.md`. A public release needs a
  new key kept outside the repository.

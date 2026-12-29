# Contributing

Issues and pull requests are welcome.

## What belongs here — and what does not

- **In the repo:** the engine (`crates/glint-core`), CLI/server (`crates/glint`),
  the Kotlin app (`android/`) and the NumPy reference (`tools/reference.py`).
- **Not in the repo:** model weights, the `.glint` file, the tokenizer data or
  any Hugging Face download. Keep changes to model-download logic in
  `ModelInstaller.kt`.

## Before you open a pull request

```sh
cargo test --release -p glint-core
cargo build --release --workspace
```

`cargo test` must pass. If you change a kernel or the forward pass, also state
which reference command you ran (`tools/reference.py`) and the measured error.

Android builds: CI (`.github/workflows/build.yml`) cross-compiles the engine for
`arm64-v8a` and builds the APK. A local build needs Android NDK r27c, JDK 17, and
Gradle 8.11.1 (`cd android && gradle assembleRelease`).

## Ground rules

- One change per pull request; keep diffs small.
- Comments explain why, not what. Match the existing style in the file you touch.
- Every number in a README or commit message carries the command that produced
  it.
- Do not commit keystores, APKs, `.glint` files or anything under `target/`.

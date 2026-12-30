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
the APK. When the repository signing secrets are available, `apk` signs the
release APK and checks it with `apksigner`; without them Gradle falls back to
debug signing, so forks and local builds work without any key.
`.github/workflows/release.yml` repeats the tests, engine builds and signed APK
on a `v*` tag (or manual dispatch), checks the signature and uploads
`glint-<version>-release.apk` to the GitHub release with notes from
`.github/release-notes/<tag>.md` when that file exists. A local APK build needs
Android SDK platform 35, JDK 17, NDK r27c and Gradle 8.11.1
(`cd android && gradle assembleRelease`). The repository has no Gradle wrapper:
install Gradle 8.11.1 yourself, or generate and commit a wrapper with
`gradle wrapper --gradle-version 8.11.1`. The Rust targets `aarch64-linux-android`
and `aarch64-unknown-linux-musl` are needed for the engines.

Release signing (maintainers only): export `GLINT_KEYSTORE_FILE` (path to a
PKCS12 keystore outside the repository), `GLINT_KEYSTORE_PASSWORD`,
`GLINT_KEY_ALIAS` and `GLINT_KEY_PASSWORD` before `gradle assembleRelease`.
Without them the release build type uses the debug key. The release keystore
and its passwords live only in GitHub Actions secrets (see `SECURITY.md`).

`tools/reference.py` needs Python 3 and NumPy (`pip install numpy`); the
repository has no `requirements.txt`.

## Ground rules

- One change per pull request; keep diffs small.
- Comments explain why, not what. Match the existing style in the file you touch.
- Every number in a README or commit message carries the command that produced
  it.
- Never add a keystore, signing key or password to the repository, git history,
  logs or code. Release signing uses the GitHub Actions secrets described in
  `SECURITY.md`; local builds without the `GLINT_KEYSTORE_*` environment
  variables get a debug-signed release APK. `android/keystore/` is ignored. Do
  not commit APKs, `.glint` files, `glint-tune.json`, built engines under
  `jniLibs`, or anything under `target/`.

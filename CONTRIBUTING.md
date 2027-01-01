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
cargo test --release -p glint-core -p glint
cargo build --release --workspace
```

`cargo test` must pass. If you change a kernel or the forward pass, also state
which reference command you ran (`tools/reference.py`) and the measured error.

Android builds: CI (`.github/workflows/build.yml`) runs two jobs. `engine`
(Ubuntu arm64) runs the tests, cross-compiles the engine for `arm64-v8a`
(bionic, so it can load the vendor OpenCL driver) and builds the static musl
fallback; `apk` calls the pinned android-kit reusable workflow
(`android-release.yml`), which builds the APK with the kit's `apk-build.sh`
using the engine from the `engine` job, checks it with `apksigner`, and runs the
kit's release readiness check. CI requires the `GLINT_KEYSTORE_*` repository
secrets and fails if they are missing; local builds without them get a
debug-signed release APK. `.github/workflows/release.yml` repeats the tests,
engine builds and signed APK on a `v*` tag (or manual dispatch), checks the
signature, updates or creates the release, and publishes `glint-<version>.apk`
with `scripts/android-kit.sh apk-publish.sh` and notes from
`.github/release-notes/<tag>.md` when that file exists (v0.3.5 and earlier used
`glint-<version>-release.apk`). A local APK build needs Android SDK
platform 35, JDK 17, NDK r27c and Gradle 8.11.1:

```sh
bash scripts/apk-build.sh --app glint --mode debug --rust-bin glint --api 29
bash scripts/apk-build.sh --app glint --mode release --rust-bin glint --api 29
```

The version comes from `android/app/build.gradle.kts`
(`bash scripts/android-kit.sh version.sh name android/app/build.gradle.kts`); see `README.md` for the
options and environment variables. The repository has no Gradle wrapper: install
Gradle 8.11.1 yourself, or generate and commit a wrapper with
`gradle wrapper --gradle-version 8.11.1` (the script uses `./gradlew` when it
exists and `gradle` otherwise). The Rust targets `aarch64-linux-android` and
`aarch64-unknown-linux-musl` are needed for the engines.

Release signing (maintainers only): export `GLINT_KEYSTORE_FILE` (path to a
PKCS12 keystore outside the repository), `GLINT_KEYSTORE_PASSWORD`,
`GLINT_KEY_ALIAS` (optional, default `glint`) and `GLINT_KEY_PASSWORD` before
`scripts/apk-build.sh --app glint --mode release --rust-bin glint --api 29`.
For local builds without them, the release build type uses the debug key. The release keystore and its passwords live only in
GitHub Actions secrets (see `SECURITY.md`); never put them in the repository, logs
or scripts.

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

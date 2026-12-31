# scripts

Shared Android build and release steps copied from
[`Ron-warrior/android-kit`](https://github.com/Ron-warrior/android-kit) at commit
`cc2c80c5ba6ee67f048df8c4b15224260c2354cb` (MIT, see `LICENSE.android-kit`).

| File | Origin | Changes for glint |
| --- | --- | --- |
| `version.sh` | `bin/version.sh` | none |
| `apk-publish.sh` | `bin/apk-publish.sh` | none |
| `apk-build.sh` | `bin/apk-build.sh` | glint's engine is a Rust binary, not a library: `--rust-bin glint` cross-compiles the binary (release profile, NDK clang, API 29 default) and `--engine <path>` installs a prebuilt bionic binary, both as `jniLibs/arm64-v8a/libglint.so`; the `--rust-lib` option is removed. Runs `./gradlew` when the repo has a wrapper, otherwise `gradle`. Debug output is named `<app>-<version>-debug.apk` so a debug APK cannot be published by accident; release output keeps the kit name `<app>-<version>.apk`. Prints the APK byte size. Reports only whether the `GLINT_KEYSTORE_*` variables are set, never their values. When `QNN_SDK_ROOT` is set, calls `stage-qnn.sh` to bundle the proprietary Qualcomm QNN HTP libraries for the Hexagon NPU. |
| `stage-qnn.sh` | glint | Copies the aarch64-android QNN HTP libraries and the Hexagon v73 skel from a Qualcomm AI Engine Direct SDK into `jniLibs/arm64-v8a` (the SDK is not redistributed here). |
| `selftest.sh` | `tests/selftest.sh` | paths adjusted to `scripts/`; example versions updated |

## Usage

From the repository root:

```sh
# debug APK with the engine cross-compiled from Rust (needs NDK + rust target)
bash scripts/apk-build.sh --app glint --mode debug --rust-bin glint

# release APK with the engine cross-compiled (signed only when the
# GLINT_KEYSTORE_* variables are exported; debug-signed otherwise)
bash scripts/apk-build.sh --app glint --mode release --rust-bin glint

# APK with an engine built elsewhere (CI uses this)
bash scripts/apk-build.sh --app glint --mode release --engine dist/glint-android

# publish the release APK with the version from build.gradle.kts
bash scripts/apk-publish.sh --app glint --version 0.3.6 --tag v0.3.6 --file dist/glint-0.3.6.apk

# script self-test (no Android tools needed)
bash scripts/selftest.sh
```

Signing inputs (read by `android/app/build.gradle.kts`, never by these scripts):
`GLINT_KEYSTORE_FILE`, `GLINT_KEYSTORE_PASSWORD`, `GLINT_KEY_ALIAS` (optional,
default `glint`), `GLINT_KEY_PASSWORD`. See the Signing section of the README.

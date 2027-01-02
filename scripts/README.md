# scripts

Small glint wrappers around the shared
[`Ron-warrior/android-kit`](https://github.com/Ron-warrior/android-kit) at the
pinned commit `48a7ac966530d637fc9a499d340652f1859ab2d2` (MIT, see
`LICENSE.android-kit`). No kit build, version or publish logic is copied here.

CI APK jobs call android-kit's reusable workflow (`android-release.yml`) at
the same pin on every push to `main`; it stamps a per-run version and the
separate publish job publishes the APK, with commit/sha256/size provenance, on
a release tag targeting the built commit. Local builds use these wrappers; the
reusable workflow runs the kit's `apk-build.sh`, signing-key decode and
readiness checks directly.

| File | Purpose |
| --- | --- |
| `android-kit.sh` | Fetches (or reuses) android-kit at the pinned commit into `${ANDROID_KIT_CACHE:-${XDG_CACHE_HOME:-$HOME/.cache}/android-kit}/<pin>` and runs one of its scripts: `version.sh`, `apk-build.sh`, `apk-verify.sh`, `apk-publish.sh`, `release-readiness.sh` or `keystore-from-env.sh`. `ANDROID_KIT_DIR` overrides the checkout with a local clone. |
| `apk-build.sh` | Calls android-kit `bin/apk-build.sh` with glint defaults (`--api 29`, engine installed as `libglint.so`) and glint-only steps around it: requires an engine (`--rust-bin glint`, `--engine PATH` or an existing `libglint.so`), and stages the Qualcomm QNN HTP libraries from `QNN_SDK_ROOT` with `stage-qnn.sh` through android-kit's `--prebuilt-jni`; without `QNN_SDK_ROOT` it removes previously staged `libQnn*.so` and `libc++_shared.so` from `jniLibs`. |
| `stage-qnn.sh` | Copies the QNN HTP runtime for Hexagon v73 from a Qualcomm AI Engine Direct (QAIRT) SDK into `jniLibs/arm64-v8a`: required are `lib/aarch64-android/{libQnnHtp.so,libQnnHtpPrepare.so,libQnnHtpV73Stub.so}` and `lib/hexagon-v73/unsigned/libQnnHtpV73Skel.so`; the script fails with a clear error if any is missing. `libQnnSystem.so` and `libQnnHtpNetRunExtensions.so` are copied when present, and `libc++_shared.so` is copied from the NDK when it can be found (`ANDROID_NDK_HOME`, `ANDROID_NDK_ROOT`, `NDK_HOME` or `GLINT_LIBCXX_SHARED`). Accepts the SDK root or a parent folder with one version folder. The SDK is not redistributed here. |
| `selftest.sh` | Tests the wrappers and version parsing; needs no Android tools. It fetches the pinned kit (or uses `ANDROID_KIT_DIR`) and uses a fake kit for wrapper option tests. |

## Usage

From the repository root:

```sh
# debug APK with the engine cross-compiled from Rust (needs NDK + rust target)
bash scripts/apk-build.sh --app glint --mode debug --rust-bin glint

# debug APK with the Hexagon NPU runtime from a local QNN SDK (proprietary; not in the repo)
QNN_SDK_ROOT=/path/to/qairt bash scripts/apk-build.sh --app glint --mode debug --rust-bin glint

# release APK with the engine cross-compiled (signed only when the
# GLINT_KEYSTORE_* variables are exported; debug-signed otherwise)
bash scripts/apk-build.sh --app glint --mode release --rust-bin glint

# APK with an engine built elsewhere (CI uses this)
bash scripts/apk-build.sh --app glint --mode release --engine dist/glint-android

# version, readiness and publish through the pinned kit
bash scripts/android-kit.sh version.sh name android/app/build.gradle.kts
bash scripts/android-kit.sh release-readiness.sh --app glint --apk dist/glint-0.3.6.apk \
  --gradle-file android/app/build.gradle.kts --expected-target-sdk 35 \
  --last-release-tag v0.3.6 --allow-rebuild-current
bash scripts/android-kit.sh apk-publish.sh --app glint --version 0.3.6.40 --tag v0.3.6.40 \
  --file dist/glint-0.3.6.40.apk --notes-file /tmp/notes.md --update-existing --target <commit>

# script self-test (no Android tools needed; needs network for the first kit fetch)
bash scripts/selftest.sh
```

Signing inputs (read by `android/app/build.gradle.kts`): `GLINT_KEYSTORE_FILE`,
`GLINT_KEYSTORE_PASSWORD`, `GLINT_KEY_ALIAS` (optional, default `glint`),
`GLINT_KEY_PASSWORD`. CI decodes the `GLINT_KEYSTORE_BASE64` secret with the
kit's `keystore-from-env.sh` and exports those four variables; `apk-build.sh`
also accepts `GLINT_KEYSTORE_BASE64` directly through android-kit. See the
Signing section of the README.

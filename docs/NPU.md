# Hexagon NPU (QNN HTP)

Glint has an optional Hexagon NPU backend for the Poco F6 / Redmi Turbo 3
(Snapdragon 8s Gen 3, Hexagon HTP v73). It uses Qualcomm AI Engine Direct (QNN,
also called QAIRT) loaded at runtime with `dlopen`. The CPU and Adreno GPU paths
stay as they are, and the engine stays on CPU/GPU when the QNN libraries are
missing or when the NPU check fails.

**Status: implemented in `main` (and may be in the rebuilt v0.3.6 APK, which is
built from `main`, but with no bundled QNN runtime libraries), and not yet run on
a phone in this repository.** All checks here ran on a
CPU-only Linux runner without the QNN SDK and without a Hexagon NPU. No speed,
accuracy or tokens/s number for the NPU is measured or claimed. The `3e-3`
error limit is a design limit (HTP matrix outputs are fp16), not a measured
result. See [What is proven here](#what-is-proven-here) and
[What still needs the phone](#what-still-needs-the-phone).

## How the NPU path works

- The engine splits multi-token (verify) matmuls by output rows: the NPU takes
  the tail `share` of the rows, rounded down to a multiple of 64 (a share of
  0.999 or more takes all rows), and the big CPU cores take the rest. The NPU
  takes only shapes with `2 <= T <= 16` tokens, `k` a multiple of 256 and at
  most 100,000 rows. One accelerator is active at a time: when the NPU takes a
  matmul, the GPU does not take it.
- The split is serial, not parallel: `QnnGraph_execute` is synchronous, so the
  NPU rows finish before `q4.rs` computes the CPU rows. The CPU and the NPU do
  not run at the same time.
- Single-token decode and the LM head (202,048 rows) stay on the CPU.
- A matrix `(n, k)` is split into 256-column groups. Each group is a symmetric
  per-channel INT4 `MatMul` (int8 storage, bitwidth 4) with updateable static
  weight tensors (`QNN_TENSOR_TYPE_UPDATEABLE_STATIC`), built once per shape.
  Meta's packed weight nibbles are shifted by 8 when staged:
  `w = q - 8` is in `[-8, 7]`. Meta's fractional fp16 offset is applied by an
  fp32 CPU correction `(8 + off) * s * sum(xq)`.
- Each layer streams its current weights into the shape's graph with
  `QnnTensor_updateGraphTensors` followed by `QnnGraph_finalize`; there is no
  context binary and the model stays in its `.glint` file. Up to four fp16
  partial sums per matrix are returned and summed on the CPU in fp32.
- A graph that fails to build is marked failed for that shape (not retried), and
  those rows run on the CPU. A failed weight update, re-finalize or
  `QnnGraph_execute` marks the shape broken and also disables the NPU path for
  the rest of the run, keeping the reason for `unavailable_reason()` /
  `glint diag`. If `QnnGraph_execute` fails, `npu::split` returns `None`: no
  launch is counted and those rows run on the CPU. The engine keeps one
  accelerator on at a time, so the GPU is off while the NPU is on.
- `q4` keeps a defensive guard for `Pending::finish` returning false: it would
  recompute the tail rows on the CPU and count it in `q4::npu_fallbacks`;
  `diag`, `nputest` and `tune` treat any such fallback as "no NPU result" and
  never report it as a zero-error NPU result. With the synchronous
  `QnnGraph_execute` path an execute failure is handled before the split is
  returned, so this guard is not expected to trigger and is not tested on a
  device. The rest of the engine is unaffected. The tuner (`glint tune` or the
  app's Speed test) turns the NPU on only after the synthetic CPU-vs-NPU checks
  and speed comparisons pass, or an explicit `--npu <share>` turns it on.
- The QNN libraries are proprietary and not in this repository. Without them
  `glint diag` reports the NPU as unavailable and the engine runs on CPU/GPU.

The exact QNN struct layouts, enum values and interface table indices are in
`crates/glint-core/src/npu.rs`. The FFI layout test
(`ffi_layout_matches_qnn_headers`) checks them against values printed from five
real Qualcomm QNN header sets from public mirrors (the core API version is
printed by each `QnnCommon.h`):

| Core API | Header source | `QNN_INTERFACE_VER_TYPE` table |
| --- | --- | --- |
| 2.18.0 | QNN SDK 2.25.0.240728, `qdsp6sw/qualcomm-ai-engine-direct-sdk` tag/ref `V2.25.0.240728` | 62 pointers |
| 2.27.0 | `qualcomm/geniex-qairt-plugin` commit `3932b9d84b` (QAIRT 2.36 era) | 68 pointers |
| 2.34.0 | `white-and-dark/qairt` branch `main` (QAIRT 2.45) | 72 pointers |
| 2.39.0 | `qualcomm/geniex-qairt-plugin` commit `75c0b6d1cd` (QAIRT 2.50) | 75 pointers |
| 2.40.0 | `qualcomm/geniex-qairt-plugin` branch `main` (`cb8556520c`, QAIRT 2.51.0) | 75 pointers |

A gcc probe compiled against all five header sets prints the same used struct
sizes and offsets, enum values, tensor types, quantization encodings, op names
and parameters, and the same first 62 `QNN_INTERFACE_VER_TYPE` field names
(later tables only append fields after slot 61). Test comments cite the header
and macro for each value. The code calls only table slots that were confirmed
from those headers; before any graph work it checks that the provider is HTP,
that the core API version is 2.18..=2.40, that the required function pointers
are not null, and that `QnnProperty_hasCapability` reports graph composition
and updateable static tensors. A library outside 2.18..=2.40 or without those
capabilities is refused with an `unavailable: ...` message instead of calling
a guessed pointer, and the engine stays on CPU/GPU. MatMul runs through
synchronous `QnnGraph_execute` (`QnnGraph_executeAsync` is not used). The tests
assert that core API 2.18, 2.27, 2.34, 2.39 and 2.40 pass, and that 2.17 and
2.41 are refused. Exact minors that were not fetched (2.19..2.26, 2.28..2.33,
2.35..2.38) rely on this identical used prefix and Qualcomm's documented
ABI-compatible append-only interface.

QNN's own documentation is in tension about the weight update path: the
2.25/2.53 supported-capabilities table lists updateable static tensors as
supported on the HTP aarch64 target (not on Windows, QNX, QCLINUX, ARM_SIDE or
HEXAGON), while the 2.53 supported-API table lists
`QnnTensor_updateGraphTensors` as not supported. The backend asks
`QnnProperty_hasCapability` for the capability at init, marks a shape broken and
disables the NPU path when a weight update or execute fails; `split` then
returns `None`, so `q4.rs` runs all rows of that matmul through its normal
CPU/GPU path and the NPU stays disabled for the rest of the run. Only an
on-device `nputest` can show whether the HTP backend accepts the update.

## QNN SDK libraries

The SDK is downloaded from Qualcomm (AI Engine Direct / QAIRT SDK for Linux).
The FFI layout was checked against five public QNN header sets, from QNN SDK
2.25.0.240728 (core API 2.18.0) to QAIRT 2.51 (core API 2.40.0); see the table
in [How the NPU path works](#how-the-npu-path-works). Libraries whose
`libQnnHtp.so` reports core API 2.18..=2.40 are accepted; other versions are
refused (see `glint diag`). Pick a version that ships
`hexagon-v73` artifacts (`Poco F6 = v73`; do not use the `v75` files from the
8 Gen 3 list, that is a different SoC). An SDK root, or a parent folder with
exactly one version folder, looks like this:

| File under `QNN_SDK_ROOT` | Needed | Why |
| --- | --- | --- |
| `lib/aarch64-android/libQnnHtp.so` | yes | HTP backend; glint `dlopen`s it |
| `lib/aarch64-android/libQnnHtpPrepare.so` | yes | CPU-side graph preparation, loaded by `libQnnHtp.so` |
| `lib/aarch64-android/libQnnHtpV73Stub.so` | yes | CPU-side proxy that talks to the v73 HTP |
| `lib/hexagon-v73/unsigned/libQnnHtpV73Skel.so` | yes | Hexagon v73 skeleton, loaded on the DSP |
| `lib/aarch64-android/libQnnSystem.so` | optional | context binary reader; not used by glint |
| `lib/aarch64-android/libQnnHtpNetRunExtensions.so` | optional | used by `qnn-net-run`; not used by glint |
| `libc++_shared.so` (from the Android NDK) | optional | C++ runtime for the QNN host libraries; `stage-qnn.sh` and Gradle copy it from the NDK when they find it (`ANDROID_NDK_HOME`, `ANDROID_NDK_ROOT`, `NDK_HOME` or `GLINT_LIBCXX_SHARED`) and warn when it is missing |

QNN looks for the stub and prepare libraries next to `libQnnHtp.so`, so all of
them go flat into the APK's `lib/arm64-v8a`. The Hexagon skeleton is found by
FastRPC through `ADSP_LIBRARY_PATH`. The SDK is not redistributed in this
repository.

## Build an APK with the NPU runtime

The app needs JDK 17, Android SDK platform 35, NDK r27c and the
`aarch64-linux-android` Rust target, as in the main README. Use
`scripts/apk-build.sh` with `QNN_SDK_ROOT` set; it calls `scripts/stage-qnn.sh`
and then Gradle:

```sh
export JAVA_HOME=/path/to/jdk17
export ANDROID_HOME=/path/to/android-sdk
export ANDROID_NDK_HOME=/path/to/android-ndk-r27c
rustup target add aarch64-linux-android

QNN_SDK_ROOT=/path/to/qairt bash scripts/apk-build.sh --app glint --mode debug --rust-bin glint --api 29
# release build (signed when GLINT_KEYSTORE_* is set, debug-signed otherwise):
# QNN_SDK_ROOT=/path/to/qairt bash scripts/apk-build.sh --app glint --mode release --rust-bin glint --api 29

# check that the NPU libraries are inside the APK (version 0.3.6 here; the name
# comes from android/app/build.gradle.kts):
unzip -l dist/glint-0.3.6-debug.apk | grep -E 'libQnn|libglint|libc\+\+_shared'
adb install -r dist/glint-0.3.6-debug.apk
```

`stage-qnn.sh` accepts the SDK version folder itself or a parent folder that
holds exactly one version folder. It fails with a list of missing files if a
required library is absent, copies the optional ones when present, and copies
`libc++_shared.so` from the NDK when it can find it (set `ANDROID_NDK_HOME`,
`ANDROID_NDK_ROOT` or `GLINT_LIBCXX_SHARED`).

A plain `QNN_SDK_ROOT=/path/to/qairt/2.25.0.240728 gradle -p android assembleDebug`
also packages the QNN runtime when `QNN_SDK_ROOT` is the SDK version folder
itself (the folder that contains `lib/`) or a parent folder that holds exactly
one QNN SDK folder (`qairt/<version>` or one level down). Gradle copies the
three required host libraries, the optional `libQnnSystem.so` and
`libQnnHtpNetRunExtensions.so` when present, and
`lib/hexagon-v73/unsigned/libQnnHtpV73Skel.so` into `build/qnn-jniLibs/arm64-v8a`,
and copies `libc++_shared.so` from the NDK when it finds it (`ANDROID_NDK_HOME`,
`ANDROID_NDK_ROOT`, `NDK_HOME` or `GLINT_LIBCXX_SHARED`; it logs a warning if it
is missing). If `QNN_SDK_ROOT` is ambiguous (several SDK folders) or incomplete
(a required library is missing), Gradle logs a warning and builds the APK
without QNN instead of failing. If `scripts/stage-qnn.sh` already copied
`libQnnHtp.so` into `src/main/jniLibs/arm64-v8a`, Gradle skips its own copy so
nothing is packaged twice. `scripts/apk-build.sh` + `scripts/stage-qnn.sh` is
the checked path, and it fails on an incomplete SDK.

Without `QNN_SDK_ROOT`, the APK builds without QNN libraries and the engine
stays on CPU/GPU. `scripts/apk-build.sh` removes any `libQnn*.so` and
`libc++_shared.so` left in `jniLibs` by an earlier run so an old stage cannot
leak into a new APK.

On the phone the app's `EngineService` sets `GLINT_QNN_LIB_DIR=<native lib
dir>`, `LD_LIBRARY_PATH=<native lib dir>:...` and
`ADSP_LIBRARY_PATH=<native lib dir>;/vendor/dsp/cdsp;/vendor/lib/rfsa/adsp;/system/lib/rfsa/adsp;/dsp`
for the engine process, and the manifest declares
`<uses-native-library android:name="libcdsprpc.so" android:required="false"/>`.
The libraries are extracted to `nativeLibraryDir` because the app uses
`android:extractNativeLibs="true"` and `useLegacyPackaging = true`.

## What to run on the Poco F6

Run the checks in this order: `nputest` first (small, no model file), then
`diag`, then the app's speed test. Keep the phone cool and stop the app's
engine before CLI runs that need memory.

### 1. `nputest`: CPU vs NPU layer check

`nputest` does not need the model file. It builds one synthetic decoder layer
with the Glimmer shapes (random packed weights, `off = -0.08`), compares the
first two matrices with the NPU share against CPU only, times the whole layer
CPU-only and with the split at `T` tokens, and prints the max relative error
and both times. It needs the **bionic** (`aarch64-linux-android`) binary, not
the static musl build, because the QNN libraries are Android shared libraries.

On the PC, build the bionic CLI (or use the `glint-android` file from the CI
`engine` artifact and rename it `glint`):

```sh
export ANDROID_NDK_HOME=/path/to/android-ndk-r27c
NDK_BIN="$ANDROID_NDK_HOME/toolchains/llvm/prebuilt/linux-x86_64/bin"
export CC_aarch64_linux_android="$NDK_BIN/aarch64-linux-android29-clang"
export AR_aarch64_linux_android="$NDK_BIN/llvm-ar"
export RANLIB_aarch64_linux_android="$NDK_BIN/llvm-ranlib"
export CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER="$CC_aarch64_linux_android"
rustup target add aarch64-linux-android
cargo build --release --bin glint --target aarch64-linux-android

adb push target/aarch64-linux-android/release/glint /data/local/tmp/glint
adb shell chmod 755 /data/local/tmp/glint

# QNN libraries for the CLI test (the app gets its own copy inside the APK)
adb shell mkdir -p /data/local/tmp/qnn
adb push "$QNN_SDK_ROOT/lib/aarch64-android/libQnnHtp.so" \
         "$QNN_SDK_ROOT/lib/aarch64-android/libQnnHtpPrepare.so" \
         "$QNN_SDK_ROOT/lib/aarch64-android/libQnnHtpV73Stub.so" \
         /data/local/tmp/qnn/
adb push "$QNN_SDK_ROOT/lib/hexagon-v73/unsigned/libQnnHtpV73Skel.so" /data/local/tmp/qnn/
adb push "$ANDROID_NDK_HOME/toolchains/llvm/prebuilt/linux-x86_64/sysroot/usr/lib/aarch64-linux-android/libc++_shared.so" /data/local/tmp/qnn/
adb shell chmod 755 /data/local/tmp/qnn/*.so
```

Then run the check (defaults: 16 tokens, share 0.3; here explicit):

```sh
adb shell 'LD_LIBRARY_PATH=/data/local/tmp/qnn:$LD_LIBRARY_PATH ADSP_LIBRARY_PATH="/data/local/tmp/qnn;/vendor/dsp/cdsp;/vendor/lib/rfsa/adsp;/system/lib/rfsa/adsp;/dsp" /data/local/tmp/glint nputest 16 0.3'
```

`nputest` takes `[T] [share] [--json]`: the defaults are `T = 16` and
`share = 0.3`; `T` must be 2..16 (single-token decode stays on the CPU) and
`share` must be in `[0.0005, 1]`. A share below 0.0005 is rejected as a bad
argument (exit code 2) because it would round to 0 (NPU off). Shares are
rounded to steps of 0.001, and the NPU row count is rounded down to a multiple
of 64, so a small share can still leave zero NPU rows and then the check fails
with an error. Add `GLINT_NPU_DEBUG=1` inside the quoted command to print QNN
error messages, and add `--json` for one JSON object. A run that works looks
like this (the values are examples of the format only, not measured results):

```text
Hexagon HTP (QNN 2.18.0) via libQnnHtp.so
max rel error X.XXXe-X (limit 3.0e-3, pass) | layer cpu N ms, cpu+npu(0.3) N ms | npu launches N
```

The first line comes from `npu::describe()`: the core API version is whatever
the loaded `libQnnHtp.so` reports, and the text after `via` is the name or path
that `dlopen` succeeded with: with only `LD_LIBRARY_PATH` set it is the plain
name `libQnnHtp.so`; if `GLINT_QNN_LIB` points to a file, it is that path.
`nputest --json` prints one JSON object with these fields: `device`, `threads`,
`tokens`, `share`, `max_rel_error`, `limit` (0.003), `pass`, `cpu_layer_ms`,
`split_layer_ms`, `npu_launches`. For example:

```sh
adb shell 'LD_LIBRARY_PATH=/data/local/tmp/qnn:$LD_LIBRARY_PATH ADSP_LIBRARY_PATH="/data/local/tmp/qnn;/vendor/dsp/cdsp;/vendor/lib/rfsa/adsp;/system/lib/rfsa/adsp;/dsp" /data/local/tmp/glint nputest 16 0.3 --json'
```

Its output has this shape (numbers and the error are placeholders for the
format only, not measured results; JSON key order is not significant):

```text
{"cpu_layer_ms":N,"device":"Hexagon HTP (QNN 2.18.0) via libQnnHtp.so","limit":0.003,"max_rel_error":e,"npu_launches":N,"pass":true,"share":0.3,"split_layer_ms":N,"threads":N,"tokens":16}
```

What the result means:

- The text line says `pass` (exit code 0) when `max rel error` is below
  `3e-3` (printed as `3.0e-3`), the same threshold `glint tune` and the app's speed test
  use (`NPU_MAX_ERROR` in `crates/glint-core/src/diag.rs`), because HTP matrix
  outputs are fp16. It says `fail` and exits with code 1 when the error is
  `3e-3` or higher.
- `npu launches` counts the NPU matmuls that ran in this process. The printed
  and JSON `npu_launches` value is the total for the whole `nputest` run: the
  result check on the first two synthetic matrices plus the split-layer timing
  on all eight synthetic matrices, both at the rounded active share (shares are
  stored in 1/1000 steps; for example `0.2496` runs as `0.250`). The check
  phase expects one NPU launch for each of the two check matrices that should
  split rows to the NPU at that share, so its expected count is 1 or 2 (at the
  default `0.3` share it is 2; a small share that rounds down to zero NPU rows
  expects 0 and gives no result). The timing phase runs three passes over every
  synthetic matrix that should split rows to the NPU at the rounded share, so
  it expects `expected_timing_launches` launches (three times the number of
  eligible synthetic matrices). At the default `nputest 16 0.3`, all eight
  synthetic matrices are eligible: the check phase expects 2 launches and the
  timing phase expects 24, so a working run reports `npu launches 26`.
  `nputest` requires every expected check launch to happen and requires that no
  run-time QNN error disabled the NPU path during the run. A partial failure
  fails the whole check: if the first matrix runs on the NPU and the second
  matrix's graph build, weight update or execute fails, the NPU is disabled and
  `nputest` exits with code 1 and an error such as `NPU disabled: <reason>` or
  `NPU disabled during nputest: <reason>`. A run with no NPU matmul (the graph
  did not run, execute failed and the rows ran on the CPU, or the output came
  from a CPU fallback) returns an error (`no NPU matmul ran ...` or `QNN HTP
  graph did not run at share ...`), so it never prints an error value from a
  CPU-only run.
  The timing pass is checked the same way: after the result check, `nputest`
  times the CPU layer and the split layer on all eight synthetic matrices. If a
  QNN error disables the NPU during that timing, or the split timing does not
  run the expected number of NPU matmuls (three passes over every matrix that
  should split rows to the NPU at the rounded active share), the check fails
  with `NPU disabled during nputest timing: <reason>` or `NPU timing ran <n> of
  <m> expected NPU matmuls at share <share>: split time proves no NPU speed
  (set GLINT_NPU_DEBUG=1 for the QNN error)` and exits with code 1, so it never
  prints a pass with a split time measured on the CPU.
- Compare `layer cpu` and `cpu+npu` yourself: a useful split should make the
  layer faster. The exit code depends only on the error check, not on the
  times. This is one synthetic layer at `T` tokens: the error check uses two
  of its matrices, and the layer timings use all eight of its matrices. It does
  not prove full-model behavior or speed.
- If it prints `nputest: ...` with an error, the QNN backend did not start, the
  graph did not run, or a QNN error disabled the NPU path during the check (the
  error includes the reason); run `glint diag` (below) and retry with
  `GLINT_NPU_DEBUG=1` in a new process. With `--json`, a runtime error prints
  one JSON object `{"error":"...","pass":false}` on stdout (the text error
  also goes to stderr) and exits with code 1. Bad arguments always exit with
  code 2.
- If the loaded library is outside QNN core API 2.18..=2.40 or lacks the
  required capabilities, the backend refuses to run and the error says why; the
  engine keeps using the GPU if a GPU share is enabled, else the CPU.

Record the actual numbers in the results table in
[BENCHMARKS.md](BENCHMARKS.md), with the build, date and QNN SDK version.

### 2. `diag`: what the phone sees

```sh
adb shell 'LD_LIBRARY_PATH=/data/local/tmp/qnn:$LD_LIBRARY_PATH ADSP_LIBRARY_PATH="/data/local/tmp/qnn;/vendor/dsp/cdsp;/vendor/lib/rfsa/adsp;/system/lib/rfsa/adsp;/dsp" /data/local/tmp/glint diag'
```

Use the same environment prefix as for `nputest` so the QNN host libraries and
the Hexagon skeleton are found.

The top-level `npu` object in the JSON has these fields:

- `target`: `"Hexagon v73 (Snapdragon 8s Gen 3, Poco F6)"`
- `devices`: `/dev/fastrpc-cdsp`, `/dev/fastrpc-cdsp-secure` and
  `/dev/adsprpc-smd` that exist, each with `openable`
- `fastrpc_lib`: whether `libcdsprpc.so` exists under `/vendor/lib64` or
  `/system/vendor/lib64`
- `reachable`: a FastRPC node is openable and `libcdsprpc.so` exists
- `loaded`: whether QNN HTP was loaded and initialised in this process
- `available`: `loaded` and no run-time QNN error has disabled the NPU
- `disabled_reason`: the run-time QNN error that disabled the NPU path (for
  example a failed `QnnGraph_execute`), or `null`
- `backend`: the backend description (for example
  `Hexagon HTP (QNN 2.18.0) via libQnnHtp.so`); after a
  run-time disable it ends with `(disabled: <reason>)`, and when QNN could not
  start it is `unavailable: <reason>`
- `enabled`: whether a positive NPU share is switched on in this process
- `used`: true only when `enabled` is true, at least one NPU matmul launched
  (`launches > 0`), `fallbacks` is 0, and there is no `disabled_reason`. Use
  `nputest` or `tune` for the result check.
- `share`: the active NPU share (`0` = off)
- `launches`: number of NPU matmuls that ran in this process
- `fallbacks`: defensive counter from `q4` (an NPU matmul whose
  `Pending::finish` returned false, after which its rows were recomputed on the
  CPU). With the synchronous `QnnGraph_execute` path it is expected to stay 0
- `why_not_used`: `null` when used; `"disabled after a QNN error: <reason>"`
  after a run-time disable; the `unavailable: <reason>` text when QNN did not
  load; `"available; --npu <share> or the speed test turns it on"` when loaded
  and switched off; `"enabled, but an NPU matmul failed and its rows ran on the
  CPU"` when `fallbacks > 0`; or `"enabled, but no NPU matmul has run yet"`
  when switched on but idle

This `npu` object is in the JSON printed by `glint diag` and in the JSON served
by the running app at `GET /v1/diag` (under `npu`; protected by the optional
`--token` like the other `/v1/*` routes; no token is set by default). The full
Speed test report is in the app's status JSON (`GET /v1/status`, field
`tune.report`), which includes this object at `system.npu`; the copied text
report (`tune.text`) contains only the single `NPU: ...` tune line described
below. The same status JSON has a `live` object: `live.npu_share` is the active
NPU share and `live.npu_disabled_reason` is the run-time error text when QNN
loaded and a QNN error then disabled the NPU path (in that case
`live.npu_share` is `0.0`); otherwise `live.npu_disabled_reason` is `null`.
The tune report's own `npu` object (`tune.report.npu`) also gets a
`disabled_reason` field when a QNN failure disabled the NPU during tuning, and
its `device` text then ends with `(disabled: <reason>)`. When a split share
passed the error check and was timed, that object also records `tested_share`,
`check_error`, `pass16_s`, `pass_est_s`, `timing_launches` and
`timing_expected`.

For the app's engine log (debug APK):

```sh
adb shell run-as ai.glint.app cat files/engine.log
```

Look for `NPU on: ...`, `NPU requested but unavailable (...); using the GPU or
CPU`, `NPU graphs ready` or `NPU graph preparation failed for some shapes: ...`.

### 3. App speed test (includes the CPU-vs-NPU check)

1. Install the debug APK built with `QNN_SDK_ROOT` (see above).
2. Open Glint, go to **Home**, find the **Speed test** panel and tap
   **Run speed test** (the button says "Waiting for the engine…" until the
   engine is ready).
3. Keep Glint open until the panel shows **Tuned for this phone**, then tap
   **Copy report** and keep the text.

The tuner (`glint_core::diag::tune`) measures flash reads, CPU threads, GPU
shares and then the NPU. When QNN HTP is loaded and not disabled, it logs
`measuring the NPU: <backend>` and runs two checks on the synthetic layer (the
first two matrices, compared with CPU only, 9 tokens):

1. All rows on the NPU (`share = 1.0`). The log line is `NPU result check (all
   rows on NPU): max error <e> (limit 3e-3)`. If the error is not below
   `3e-3`, the tuner logs `NPU rejected: result check error <e> is above the
   limit 3e-3; staying on CPU/GPU` and the NPU is not used. After that check
   the tuner times the 16-token synthetic pass at share 1.0. If a QNN error
   disables the NPU during that timing, it logs `NPU disabled during all-rows
   timing: <reason>; no split share tested`, keeps the reason in the report,
   and does not test a split share; the skipped candidate step logs `NPU share
   <N>% not tested: NPU disabled during all-rows timing: <reason>` and records
   `tested_share` without a result.
2. One candidate split share: `best_pass / (best_pass + full)` clamped to
   0.15..0.9 and rounded to a step of 0.05, where `best_pass` is the best CPU
   16-token synthetic pass time (layer time times the model's layer count, 52
   for Glimmer) and `full` is the all-NPU 16-token synthetic pass time. The
   tuner enables that share, runs the
   9-token result check, and then times the 16-token synthetic pass at the same
   share (the rounded share the engine actually uses: shares are stored in
   1/1000 steps, and the check and expected launch counts use that rounded
   share). If the error is below `3e-3`, the log line is `NPU share <N>%:
   result check error <e> (limit 3e-3), synthetic pass <x> s, pass estimate
   <y> s (CPU only <z> s)`, where `pass estimate = max(stream GB / measured
   flash GB/s, compute)`. If the error is at or above `3e-3`, the log line is
   `NPU share <N>% rejected: result check error <e> is above the limit 3e-3`.
   The split timing must also run the expected NPU matmuls with no disable: the
   tuner counts NPU launches (`timing_launches`) against the expected count
   (three passes over the matrices that should split rows to the NPU at that
   rounded share, `timing_expected`). If QNN disables the NPU during the
   timing it logs
   `NPU share <N>% rejected: NPU disabled during timing: <reason>`; if the
   timing ran fewer or more launches than expected it logs `NPU share <N>%
   rejected: timing ran <n> of <m> expected NPU matmuls; split time proves no
   NPU speed`. In either case the split share is not chosen.

The tuner writes a positive `npu_share` to `glint-tune.json` only when the
candidate check error is below `3e-3`, the split timing ran every expected NPU
matmul with no QNN error disabling the NPU, the 16-token synthetic pass is more
than 5% faster than `best_pass`, and its pass estimate is no more than 2% slower
than the best CPU pass estimate. When a tuned GPU share beats the CPU pass
estimate by more than 5%, the NPU also must either have a pass estimate more
than 5% better than the best GPU pass estimate, or a synthetic pass more than
5% faster than the best GPU synthetic pass with a pass estimate no more than 2%
slower than the GPU pass estimate. When the NPU is chosen, `npu_share` is
written and `gpu_share` becomes 0 (one accelerator at a time).

A candidate share that rounds down to zero NPU rows produces no result. If the
9-token check produced no NPU result (the graph did not run, execute failed and
the rows ran on the CPU, or the output came from a CPU fallback), the log line
is `NPU graph did not run at share <N>% (set GLINT_NPU_DEBUG=1 for the QNN
error)`; for the all-rows check it is `NPU graph did not run (set
GLINT_NPU_DEBUG=1 for the QNN error)`. In those cases the NPU is not used.
The selected accelerator is applied to the running engine by the speed test and
passed again on later starts.

#### The NPU switch and `glint-tune.json`

`glint-tune.json` sits next to the model
(`/sdcard/Android/data/ai.glint.app/files/glint-tune.json` in the app). A
version 3 file stores `npu_share`; older files are treated as `0`. The app's
Home screen has a **Hexagon NPU** panel and switch:

- Switch on (default), version 3 file, positive `npu_share` that rounds to at
  least one 0.1% step: `EngineService` rounds the share to 0.1% steps and
  starts the engine with `--npu <share>` (for example `--npu 0.300`; a share
  that rounds to 1.000 takes all rows).
- Switch on and `npu_share` is positive but below 0.0005: it rounds to 0, so
  `EngineService` starts the engine with `--npu off`.
- Switch on and `npu_share` is `0`, missing, or the file is older than version
  3: no `--npu` flag is passed, so the engine reads `glint-tune.json` (off).
- Switch off: `EngineService` starts the engine with `--npu off`.
- If the APK has no `libQnnHtp.so`, the panel says "Not in this build" and the
  engine stays on CPU/GPU.
- If QNN loaded but a run-time QNN error disabled it, `live.npu_disabled_reason`
  in `GET /v1/status` is not null (and `live.npu_share` is `0.0`). The panel
  title then says "Disabled after an error" and its description shows
  "The engine stopped using the NPU for this run: <reason>. It stays on the GPU
  or CPU until the engine restarts." The summary line under "Speed (last
  reply)" says "Hexagon NPU disabled after an error: it stays on the CPU/GPU
  for this run" (or adds the GPU share if a GPU share is set). The engine stays
  on the GPU or CPU until it restarts.

The copied speed-test report has one NPU line. When the NPU was chosen it
reads:

```text
NPU: <backend> -> share <N>%, result check error <e> (limit 3e-3), synthetic pass <x> s, pass est <y> s
```

When a result check error was recorded but the NPU was not chosen (error too
high, or the split did not pass the speed comparison against the CPU and GPU
choices) it reads `NPU: <backend> -> not used, result check error <e> (limit
3e-3)`. Otherwise it reads `NPU: <backend> -> not used`. If a QNN failure
disabled the NPU path during tuning, `<backend>` includes the `(disabled:
<reason>)` suffix and the tune report's `npu` object (`tune.report.npu` in
`GET /v1/status`) has an extra `disabled_reason` field with the same reason.

The CLI equivalent is `glint tune <model>`. It needs the bionic binary and the
QNN libraries on `LD_LIBRARY_PATH`/`ADSP_LIBRARY_PATH` as for `nputest` (the
static musl binary cannot load the QNN libraries), and write access to the
model folder:

```sh
adb shell 'LD_LIBRARY_PATH=/data/local/tmp/qnn:$LD_LIBRARY_PATH ADSP_LIBRARY_PATH="/data/local/tmp/qnn;/vendor/dsp/cdsp;/vendor/lib/rfsa/adsp;/system/lib/rfsa/adsp;/dsp" /data/local/tmp/glint tune /sdcard/Android/data/ai.glint.app/files/glimmer-1.5-30b.glint'
```

If the model folder is not writable from the shell, use the app's Speed test
instead; it writes `glint-tune.json` in the app's own files folder. On Android
11 and later `adb shell` often cannot read `/sdcard/Android/data` at all
(scoped storage). If that happens, use the app's Speed test, or for a debug APK
run the command through `run-as ai.glint.app` with a shell-readable path, or
copy the model to a shell-readable path.

### 4. Use the NPU for chat or benchmark (optional)

After a passing check, start the engine with `--npu <share>` (or rely on
`glint-tune.json`):

```sh
adb shell 'LD_LIBRARY_PATH=/data/local/tmp/qnn:$LD_LIBRARY_PATH ADSP_LIBRARY_PATH="/data/local/tmp/qnn;/vendor/dsp/cdsp;/vendor/lib/rfsa/adsp;/system/lib/rfsa/adsp;/dsp" /data/local/tmp/glint bench /sdcard/Android/data/ai.glint.app/files/glimmer-1.5-30b.glint --npu 0.3 --json > /data/local/tmp/bench-npu.json 2> /data/local/tmp/bench-npu.log'
adb pull /data/local/tmp/bench-npu.json
adb pull /data/local/tmp/bench-npu.log
```

The same scoped-storage limit applies to `tune` and `bench` on Android 11 and
later: if the shell cannot open `/sdcard/Android/data/...`, use a shell-readable
model path or, for a debug APK, `run-as ai.glint.app`; the app's Speed test is
the fallback for tuning without shell file access.

For the CPU-only baseline, run the same command with `--npu off --gpu off`
(with only `--npu off`, a tuned GPU share from `glint-tune.json` stays on).
Without `--npu`, the share comes from `glint-tune.json` when there is one.
`--npu <share>` accepts `off`, `0`, or a share in `[0.0005, 1]`; a positive
value below 0.0005 is rejected with a clear error. Shares are rounded to 1/1000
steps, and the NPU takes the tail rows, rounded down to a multiple of 64 (0.999
or more takes all rows). `GLINT_NO_NPU=1` also disables the NPU backend. `glint
bench --json` includes `config.npu_share`. In `GET /v1/status` (protected by
`--token` when one is set), `live.npu_share` is the active NPU share and
`live.npu_disabled_reason` holds the reason when QNN loaded and a run-time
error disabled the NPU path (then `live.npu_share` is `0.0`), else it is
`null`. Compare the runs with the same model, thread count and tuning file, and
record only measured values in [BENCHMARKS.md](BENCHMARKS.md).

## What is proven here

All of this ran on CPU-only CI or a Linux PC, with no QNN SDK and no phone:

- `cargo test --release -p glint-core -p glint` passes: 18 `glint` tests and
  21 `glint-core` tests, 0 ignored. `cargo clippy --all-targets` completes and
  reports pre-existing warnings (none in `npu.rs` or `diag.rs`; `-D warnings` is
  not clean on the base commit either).
- `ffi_layout_matches_qnn_headers` checks QNN struct sizes, field offsets, enum
  values and interface-table byte offsets against values printed from five real
  QNN header sets (core API 2.18.0, 2.27.0, 2.34.0, 2.39.0 and 2.40.0; see the
  table in [How the NPU path works](#how-the-npu-path-works)); the test comments
  cite the header and macro for each value. It also checks all 62
  function-table slot names transcribed from `QnnInterface.h` against the
  `IDX_*` indices used by the code.
- `init_gates_from_interface` and `api_version_and_capability_gates` drive the
  init checks with mock interface tables: core API 2.18, 2.27, 2.34, 2.39 and
  2.40 pass; core API 2.17 and 2.41, a non-HTP provider, a missing required
  capability and a missing required function slot are refused; a complete
  interface passes and `QnnLog_create` gets a NULL callback.
- `mock_qnn_end_to_end` runs without Qualcomm libraries and is not ignored: it
  drives an in-process QNN interface table through backend, device and context
  creation, graph creation, 10 MatMul and 6 ElementWiseAdd nodes per graph, native
  intermediate tensors, `updateGraphTensors` + re-finalize weight updates,
  synchronous execute, separate 64-row and 128-row graphs plus a 192-row case
  that splits into a 64-row NPU tail (rows 128..192) and CPU rows 0..128,
  fp16 partial sums, the fp32 offset correction, unique tensor and node names
  across two graphs in one context, the `t = 1` CPU skip, and a failed execute
  that returns `None` and disables the NPU so later matmuls do not retry it;
  it compares the output with a scalar reference. Its mock also rejects
  duplicate tensor names, wrong handles, wrong tensor versions or data formats,
  nodes added after finalize, and execute before the weight update and
  re-finalize. It proves the Rust bookkeeping and split math, not that the real
  HTP accepts the graph.
- Unit tests `staging_and_correction_match_meta_formula`,
  `signed_nibble_and_split_rows` and `share_rounding_is_consistent` cover the
  weight staging (nibble shift, scales), the fp32 offset correction against a
  scalar reference, the share rounding (1/1000 steps; a positive share below
  0.0005 is off) and the row split.
- Diagnostic and CLI logic is covered without QNN hardware:
  `expected_npu_launches_mirror_the_npu_row_split`,
  `expected_timing_launches_use_the_rounded_npu_share` and
  `npu_result_requires_every_expected_launch_and_no_cpu_fallback` check that a
  result counts only when every expected NPU launch happened with no CPU
  fallback, and that the timing launch count uses the rounded active share
  (raw `0.2496` runs as `0.250`; at the default `16` tokens and `0.3` share the
  eight synthetic matrices expect 24 timing launches, three passes of eight);
  `npu_report_never_claims_use_without_a_real_valid_launch`,
  `text_report_handles_npu_states_without_inventing_values` and
  `npu_selftest_rejects_bad_arguments_before_touching_qnn` cover the diag report
  and the argument checks; `nputest_failure_requires_a_real_launch_and_no_disable`
  covers the nputest failure rule; and
  `runtime_npu_disable_is_reported_honestly` plus
  `tune_note_names_the_active_accelerator` cover the `/v1/status`
  `live.npu_share` / `live.npu_disabled_reason` rule and the tune note.
- `scripts/stage-qnn.sh` and `scripts/apk-build.sh` were tested with a fake SDK
  layout for missing files, nested version folders and copying.
- The Gradle QNN staging logic was tested with dummy library files only. The APK
  was not built with real QNN libraries here.

## What still needs the phone

None of the following has been observed in this repository; do not treat the
code as proof:

- Whether the real QNN HTP v73 backend initialises on the Poco F6 with the SDK
  version Rohan downloads, and whether it reports the required capabilities
  (`glint diag`: `loaded: true`, `available: true`, `disabled_reason: null`).
- Whether the HTP backend accepts the updateable static INT4 MatMul graph with
  per-256-column groups, finalizes it, and accepts
  `QnnTensor_updateGraphTensors` + `QnnGraph_finalize` weight updates in a
  later pass (`glint nputest`, `GLINT_NPU_DEBUG=1`). QNN's supported-API table
  and its supported-capabilities table disagree on `QnnTensor_updateGraphTensors`
  for HTP (see "How the NPU path works"); the runtime capability check, the
  disable-on-failure fallback and the on-device test decide.
- The real CPU-vs-NPU max relative error on the phone and whether it stays
  below `3e-3` (`glint nputest`, app Speed test report). `nputest` and the
  tuner use one synthetic layer, not the full 30B model.
- Full-model output quality, perplexity or task score with the NPU on. Nothing
  in the repo measures a full-model CPU-vs-NPU comparison.
- Speed, tokens/s, prefill speed, thermal behaviour, battery use and stability
  of the NPU path, including whether the serial split (NPU rows finish before
  the CPU rows start) gives any gain. The repo has no measured NPU number.
- Whether the app's packaging (native library path, `ADSP_LIBRARY_PATH`,
  `libcdsprpc.so` manifest entry, optional `libc++_shared.so`) is sufficient on
  HyperOS. Only an APK build with `QNN_SDK_ROOT` and an install on the phone
  can show this.

## Environment variables and flags

| Name | Meaning |
| --- | --- |
| `GLINT_QNN_LIB` | Path to `libQnnHtp.so` or to its folder: a value ending in `.so` (or containing `.so.`) is used as the file, any other value gets `/libQnnHtp.so` added. Tried first; if it cannot be loaded the default search list below is still tried |
| `GLINT_QNN_LIB_DIR` | Folder that contains `libQnnHtp.so`; tried after `GLINT_QNN_LIB` and before the default search list |
| `GLINT_NO_NPU` | Set it (for example `GLINT_NO_NPU=1`) to disable the NPU backend even if the libraries exist |
| `GLINT_NPU_DEBUG` | Set it (for example `GLINT_NPU_DEBUG=1`) to print QNN error messages; `diag::npu_check` also prints up to 6 rows per matrix (two matrices, so up to 12 rows) whose error is above `1e-3` |
| `GLINT_LIBCXX_SHARED` | Path to `libc++_shared.so` for `scripts/stage-qnn.sh` and the Gradle QNN staging task |
| `QNN_SDK_ROOT` | QNN SDK folder used by `scripts/stage-qnn.sh`, `scripts/apk-build.sh` and Gradle |
| `--npu <share\|off>` | CLI share of multi-token (2..16 tokens) matmul rows on the NPU: `off`, `0`, or `[0.0005, 1]` (default: from `glint-tune.json`, else off; falls back to GPU/CPU if unavailable). A positive share below 0.0005 is rejected with a clear error; a positive `npu_share` below 0.0005 in `glint-tune.json` rounds to 0 (NPU off). Shares are rounded to 1/1000 steps. The NPU takes the tail rows, rounded down to a multiple of 64 (0.999 or more takes all rows). CPU and NPU rows run one after the other, not in parallel |

The default library search also tries `libQnnHtp.so` in the default loader
path and looks next to the `glint` binary, in `/data/local/tmp`,
`/data/local/tmp/qnn`, `/vendor/lib64`, `/system/vendor/lib64` and
`/odm/lib64`.

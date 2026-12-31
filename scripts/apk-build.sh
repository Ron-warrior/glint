#!/usr/bin/env bash
# Build the Android APK of an app that keeps its Android project in android/.
#
#   apk-build.sh --app glint [--rust-bin glint | --engine <path>] [--mode debug|release] [--out dist]
#
# Steps: (optional) cross-compile a Rust binary for arm64-v8a and copy it into
# android/app/src/main/jniLibs/arm64-v8a/libglint.so (or copy a prebuilt one),
# run Gradle, then copy the APK to dist/<app>-<version>[-debug].apk and print
# its size and SHA-256. The version comes from scripts/version.sh reading
# android/app/build.gradle.kts, the same file CI uses.
#
# Signing (release mode): android/app/build.gradle.kts reads the release key
# from the environment and falls back to debug signing when it is missing:
#   GLINT_KEYSTORE_FILE (PKCS12 keystore path outside the repository)
#   GLINT_KEYSTORE_PASSWORD
#   GLINT_KEY_ALIAS (optional, default "glint")
#   GLINT_KEY_PASSWORD
# This script only reports whether those variables are set; it never prints
# their values and never reads or stores the keystore.
#
# QNN NPU runtime (optional): when QNN_SDK_ROOT points at a Qualcomm AI Engine
# Direct (QAIRT) SDK with the aarch64-android and hexagon-v73 libraries,
# scripts/stage-qnn.sh copies them next to libglint.so so the app can load the
# Hexagon NPU backend. Without QNN_SDK_ROOT the APK stays on CPU/GPU and any
# libQnn*.so left in jniLibs by an earlier build is removed.
#
# Needs: JDK 17, Android SDK, and for --rust-bin: the Rust target
# aarch64-linux-android plus the Android NDK. Tool folders default to
# /tmp/tools/{jdk,android-sdk,ndk}; override JAVA_HOME, ANDROID_HOME and
# ANDROID_NDK_HOME. Run it from the project root.
set -euo pipefail

APP=""
RUST_BIN=""
ENGINE=""
MODE=debug
OUT=dist
API=29

while [ $# -gt 0 ]; do
    case "$1" in
        --app) APP=${2:?}; shift 2 ;;
        --rust-bin) RUST_BIN=${2:?}; shift 2 ;;
        --engine) ENGINE=${2:?}; shift 2 ;;
        --mode) MODE=${2:?}; shift 2 ;;
        --out) OUT=${2:?}; shift 2 ;;
        --api) API=${2:?}; shift 2 ;;
        -h|--help) awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; exit 0 ;;
        *) echo "unknown arg: $1" >&2; exit 2 ;;
    esac
done
[ -n "$APP" ] || { echo "need --app NAME" >&2; exit 2; }
case "$MODE" in debug|release) ;; *) echo "--mode must be debug or release" >&2; exit 2 ;; esac
[ -z "$RUST_BIN" ] || [ -z "$ENGINE" ] || { echo "use either --rust-bin or --engine" >&2; exit 2; }

ROOT=$(pwd)
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
[ -d "$ROOT/android" ] || { echo "no android/ folder in $ROOT" >&2; exit 1; }

export JAVA_HOME="${JAVA_HOME:-/tmp/tools/jdk}"
export ANDROID_HOME="${ANDROID_HOME:-/tmp/tools/android-sdk}"
export ANDROID_NDK_HOME="${ANDROID_NDK_HOME:-/tmp/tools/ndk}"
export ANDROID_SDK_ROOT="$ANDROID_HOME"
export PATH="$JAVA_HOME/bin:$HOME/.cargo/bin:$PATH"

ENGINE_DEST="$ROOT/android/app/src/main/jniLibs/arm64-v8a"

if [ -n "$RUST_BIN" ]; then
    NDK_BIN="$ANDROID_NDK_HOME/toolchains/llvm/prebuilt/linux-x86_64/bin"
    CLANG="$NDK_BIN/aarch64-linux-android${API}-clang"
    [ -x "$CLANG" ] || { echo "NDK clang not found at $CLANG (set ANDROID_NDK_HOME or --api)" >&2; exit 1; }
    export CC_aarch64_linux_android="$CLANG"
    export AR_aarch64_linux_android="$NDK_BIN/llvm-ar"
    export RANLIB_aarch64_linux_android="$NDK_BIN/llvm-ranlib"
    export CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER="$CLANG"
    export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-/tmp/target-build}"
    # The engine is a binary, not a library; it is always built optimized.
    cargo build --release --bin "$RUST_BIN" --target aarch64-linux-android
    ENGINE="$CARGO_TARGET_DIR/aarch64-linux-android/release/$RUST_BIN"
    [ -f "$ENGINE" ] || { echo "$ENGINE was not produced" >&2; exit 1; }
fi

if [ -n "$ENGINE" ]; then
    [ -f "$ENGINE" ] || { echo "no engine binary: $ENGINE" >&2; exit 1; }
    mkdir -p "$ENGINE_DEST"
    install -m 755 "$ENGINE" "$ENGINE_DEST/libglint.so"
    echo "engine: $ENGINE_DEST/libglint.so ($(stat -c %s "$ENGINE_DEST/libglint.so") bytes)"
fi
[ -f "$ENGINE_DEST/libglint.so" ] || {
    echo "no engine in $ENGINE_DEST/libglint.so (pass --rust-bin NAME or --engine PATH)" >&2
    exit 1
}
# Optional: bundle the Qualcomm QNN HTP runtime for the Hexagon NPU when a QNN
# SDK is provided (it is proprietary and not in this repository).
if [ -n "${QNN_SDK_ROOT:-}" ]; then
    STAGE_QNN="$HERE/stage-qnn.sh"
    [ -f "$STAGE_QNN" ] || { echo "QNN_SDK_ROOT is set but $STAGE_QNN is missing" >&2; exit 1; }
    bash "$STAGE_QNN" "$QNN_SDK_ROOT" "$ENGINE_DEST"
else
    # Keep the APK consistent: do not package QNN libraries staged by an old build.
    shopt -s nullglob
    stale=("$ENGINE_DEST"/libQnn*.so "$ENGINE_DEST/libc++_shared.so")
    shopt -u nullglob
    if [ "${#stale[@]}" -gt 0 ]; then
        rm -f "${stale[@]}"
        echo "qnn: not bundled (QNN_SDK_ROOT is not set); removed ${#stale[@]} previously staged QNN libraries"
    fi
fi

GRADLE_FILE="$ROOT/android/app/build.gradle.kts"
[ -f "$GRADLE_FILE" ] || GRADLE_FILE="$ROOT/android/app/build.gradle"
VERSION=$(bash "$HERE/version.sh" name "$GRADLE_FILE")

TASK=assembleDebug
APK_GLOB="app/build/outputs/apk/debug/app-debug.apk"
NAME="${APP}-${VERSION}-debug.apk"
if [ "$MODE" = release ]; then
    TASK=assembleRelease
    APK_GLOB="app/build/outputs/apk/release/app-release.apk"
    NAME="${APP}-${VERSION}.apk"
fi

GRADLE=gradle
[ -x "$ROOT/android/gradlew" ] && GRADLE="./gradlew"
echo "building $APP $VERSION ($MODE)"
if [ "$MODE" = release ]; then
    if [ -n "${GLINT_KEYSTORE_FILE:-}" ] && [ -n "${GLINT_KEYSTORE_PASSWORD:-}" ] && [ -n "${GLINT_KEY_PASSWORD:-}" ]; then
        echo "release signing: GLINT_KEYSTORE_FILE, GLINT_KEYSTORE_PASSWORD and GLINT_KEY_PASSWORD are set"
    else
        echo "release signing: GLINT_KEYSTORE_FILE, GLINT_KEYSTORE_PASSWORD or GLINT_KEY_PASSWORD is not set; Gradle falls back to debug signing"
    fi
fi
( cd "$ROOT/android" && "$GRADLE" --no-daemon "$TASK" )

SRC="$ROOT/android/$APK_GLOB"
[ -f "$SRC" ] || SRC=$(find "$ROOT/android/app/build/outputs/apk/$MODE" -name '*.apk' | head -1)
[ -n "$SRC" ] && [ -f "$SRC" ] || { echo "no APK produced" >&2; exit 1; }
case "$OUT" in
    /*) OUT_DIR="$OUT" ;;
    *) OUT_DIR="$ROOT/$OUT" ;;
esac
mkdir -p "$OUT_DIR"
DEST_APK="$OUT_DIR/$NAME"
cp "$SRC" "$DEST_APK"
echo "APK: $DEST_APK"
echo "size: $(stat -c %s "$DEST_APK") bytes"
sha256sum "$DEST_APK"

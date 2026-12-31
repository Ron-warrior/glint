#!/usr/bin/env bash
# Stage the Qualcomm AI Engine Direct (QNN / QAIRT) HTP libraries for the
# Hexagon v73 NPU in the Poco F6 (Snapdragon 8s Gen 3) into the Android app's
# jniLibs folder.
#
#   scripts/stage-qnn.sh [QNN_SDK_ROOT] [dest-dir]
#
# QNN_SDK_ROOT may also come from the environment. The QNN runtime is
# proprietary and is not kept in this repository; download the Qualcomm AI
# Engine Direct (QAIRT) SDK for Linux that contains the aarch64-android and
# hexagon-v73 artifacts. An SDK root, or a parent folder that holds exactly
# one SDK version folder, must contain:
#
#   lib/aarch64-android/libQnnHtp.so                    HTP backend (dlopened by glint)
#   lib/aarch64-android/libQnnHtpPrepare.so             CPU-side graph preparation
#   lib/aarch64-android/libQnnHtpV73Stub.so             CPU-side proxy for the v73 HTP
#   lib/hexagon-v73/unsigned/libQnnHtpV73Skel.so        Hexagon v73 skeleton
#
# Optional, copied when present:
#
#   lib/aarch64-android/libQnnSystem.so                 context binary reader (not used by glint)
#   lib/aarch64-android/libQnnHtpNetRunExtensions.so    qnn-net-run extensions (not used by glint)
#   libc++_shared.so from the Android NDK                  C++ runtime used by QNN on Android
#                                                          (found via ANDROID_NDK_HOME/ANDROID_NDK_ROOT or
#                                                          GLINT_LIBCXX_SHARED; a warning is printed if absent)
#
# All files go flat into <dest-dir> (default:
# <repo>/android/app/src/main/jniLibs/arm64-v8a). QNN looks for the stub and
# prepare libraries next to libQnnHtp.so; the app finds the skel library through
# ADSP_LIBRARY_PATH. scripts/apk-build.sh calls this script when QNN_SDK_ROOT is
# set:
#
#   QNN_SDK_ROOT=/path/to/qairt bash scripts/apk-build.sh --app glint --mode debug --rust-bin glint
#
# Without the QNN libraries the APK still builds and the engine stays on CPU/GPU.
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(cd "$HERE/.." && pwd)
SDK=${1:-${QNN_SDK_ROOT:-}}
DEST=${2:-"$ROOT/android/app/src/main/jniLibs/arm64-v8a"}

die() {
    echo "stage-qnn: error: $*" >&2
    exit 1
}

if [ -z "$SDK" ]; then
    echo "usage: $0 [QNN_SDK_ROOT] [dest-dir]" >&2
    echo "  QNN_SDK_ROOT is the path to a Qualcomm AI Engine Direct (QAIRT) SDK folder" >&2
    echo "  with lib/aarch64-android and lib/hexagon-v73 (or its parent folder)." >&2
    exit 2
fi
[ -d "$SDK" ] || die "QNN_SDK_ROOT is not a directory: $SDK"
SDK=$(cd "$SDK" && pwd)

# Accept the SDK root itself, or a parent such as .../qairt that holds one
# version folder (e.g. .../qairt/2.25.0.241029).
resolve_sdk() {
    local s=$1 d root
    if [ -d "$s/lib/aarch64-android" ]; then
        printf '%s\n' "$s"
        return 0
    fi
    local -a found=()
    for d in "$s"/lib/aarch64-android "$s"/qairt/*/lib/aarch64-android "$s"/*/lib/aarch64-android; do
        [ -d "$d" ] || continue
        root=${d%/lib/aarch64-android}
        local seen=0 f
        for f in ${found[@]+"${found[@]}"}; do
            [ "$f" = "$root" ] && seen=1 && break
        done
        [ "$seen" = 0 ] && found+=("$root")
    done
    if [ "${#found[@]}" -eq 1 ]; then
        printf '%s\n' "${found[0]}"
        return 0
    fi
    if [ "${#found[@]}" -gt 1 ]; then
        echo "stage-qnn: error: several QNN SDK folders found under $s; pass the version folder as QNN_SDK_ROOT:" >&2
        printf '  %s\n' "${found[@]}" >&2
        return 2
    fi
    return 1
}

RESOLVED=$(resolve_sdk "$SDK") || {
    rc=$?
    [ "$rc" = 2 ] && exit 2
    die "not a QNN SDK (no lib/aarch64-android under $SDK): $SDK"
}
SDK=$RESOLVED

REQ_HOST=(
    libQnnHtp.so
    libQnnHtpPrepare.so
    libQnnHtpV73Stub.so
)
OPT_HOST=(
    libQnnSystem.so
    libQnnHtpNetRunExtensions.so
)
SKEL_REL="lib/hexagon-v73/unsigned/libQnnHtpV73Skel.so"

missing=()
for lib in "${REQ_HOST[@]}"; do
    [ -s "$SDK/lib/aarch64-android/$lib" ] || missing+=("lib/aarch64-android/$lib")
done
[ -s "$SDK/$SKEL_REL" ] || missing+=("$SKEL_REL")
if [ "${#missing[@]}" -gt 0 ]; then
    echo "stage-qnn: error: $SDK is not a complete QNN SDK for Hexagon v73. Missing:" >&2
    printf '  %s\n' "${missing[@]}" >&2
    cat >&2 <<'EOF'
A Qualcomm AI Engine Direct (QAIRT) SDK for Linux must contain:
  lib/aarch64-android/libQnnHtp.so
  lib/aarch64-android/libQnnHtpPrepare.so
  lib/aarch64-android/libQnnHtpV73Stub.so
  lib/hexagon-v73/unsigned/libQnnHtpV73Skel.so
Download the SDK from Qualcomm (it is proprietary and not part of this repo).
EOF
    exit 1
fi

mkdir -p "$DEST"
copied=0
for lib in "${REQ_HOST[@]}"; do
    install -m 755 "$SDK/lib/aarch64-android/$lib" "$DEST/$lib"
    echo "qnn: staged $lib"
    copied=$((copied + 1))
done
install -m 755 "$SDK/$SKEL_REL" "$DEST/libQnnHtpV73Skel.so"
echo "qnn: staged libQnnHtpV73Skel.so (Hexagon v73)"
copied=$((copied + 1))

for lib in "${OPT_HOST[@]}"; do
    src="$SDK/lib/aarch64-android/$lib"
    if [ -s "$src" ]; then
        install -m 755 "$src" "$DEST/$lib"
        echo "qnn: staged $lib (optional)"
        copied=$((copied + 1))
    else
        echo "qnn: optional $lib not in this SDK (skipped)"
    fi
done

# The QNN Android host libraries use the NDK C++ runtime; Qualcomm's Android QNN
# deployment guides put libc++_shared.so next to them. Copy it from the NDK when
# it can be found; the APK still works without QNN if it is missing.
LIBCXX=""
if [ -n "${GLINT_LIBCXX_SHARED:-}" ] && [ -s "${GLINT_LIBCXX_SHARED}" ]; then
    LIBCXX=$GLINT_LIBCXX_SHARED
else
    for ndk in "${ANDROID_NDK_HOME:-}" "${ANDROID_NDK_ROOT:-}" "${NDK_HOME:-}"; do
        [ -n "$ndk" ] || continue
        shopt -s nullglob
        for f in "$ndk"/toolchains/llvm/prebuilt/*/sysroot/usr/lib/aarch64-linux-android/libc++_shared.so; do
            [ -s "$f" ] && LIBCXX=$f && break
        done
        shopt -u nullglob
        [ -n "$LIBCXX" ] && break
    done
fi
if [ -n "$LIBCXX" ]; then
    install -m 755 "$LIBCXX" "$DEST/libc++_shared.so"
    echo "qnn: staged libc++_shared.so (from $LIBCXX)"
    copied=$((copied + 1))
else
    echo "qnn: warning: libc++_shared.so not found; set ANDROID_NDK_HOME (or GLINT_LIBCXX_SHARED) if the QNN HTP libraries fail to load because of it" >&2
fi

echo "qnn: staged $copied libraries from $SDK into $DEST"

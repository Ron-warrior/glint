#!/usr/bin/env bash
# Stage the Qualcomm AI Engine Direct (QNN) HTP libraries for the Poco F6
# (Hexagon v73) into the Android app's jniLibs folder.
#
#   scripts/stage-qnn.sh <QNN_SDK_ROOT> [dest-dir]
#
# The QNN runtime is proprietary and not kept in this repository. Download the
# Qualcomm AI Engine Direct SDK (Linux, aarch64-android + hexagon-v73) and set
# QNN_SDK_ROOT (or pass it as the first argument) when building the APK:
#
#   QNN_SDK_ROOT=/path/to/qairt scripts/apk-build.sh --app glint --mode release --engine dist/glint-android
#
# Without this step the APK still builds and the engine stays on CPU/GPU.
set -euo pipefail

SDK=${1:-${QNN_SDK_ROOT:-}}
DEST=${2:-android/app/src/main/jniLibs/arm64-v8a}
if [ -z "$SDK" ]; then
    echo "usage: $0 <QNN_SDK_ROOT> [dest-dir]" >&2
    exit 2
fi
if [ ! -d "$SDK/lib/aarch64-android" ]; then
    echo "not a QNN SDK (missing lib/aarch64-android): $SDK" >&2
    exit 1
fi
mkdir -p "$DEST"

HOST_LIBS=(
    libQnnHtp.so
    libQnnHtpPrepare.so
    libQnnHtpV73Stub.so
    libQnnHtpV73CalculatorStub.so
    libQnnHtpNetRunExtensions.so
    libQnnSystem.so
    libQnnHtpProfilingReader.so
    libQnnHtpOptraceProfilingReader.so
)
for lib in "${HOST_LIBS[@]}"; do
    src="$SDK/lib/aarch64-android/$lib"
    if [ -f "$src" ]; then
        install -m 755 "$src" "$DEST/$lib"
        echo "qnn: $lib"
    else
        echo "qnn: warning: $lib not found in $SDK/lib/aarch64-android" >&2
    fi
done

SKEL="$SDK/lib/hexagon-v73/unsigned/libQnnHtpV73Skel.so"
if [ -f "$SKEL" ]; then
    # Do not strip this library in the APK: its Hexagon signature/CRC is checked.
    install -m 755 "$SKEL" "$DEST/libQnnHtpV73Skel.so"
    echo "qnn: libQnnHtpV73Skel.so (Hexagon v73)"
else
    echo "qnn: warning: Hexagon v73 skel not found at $SKEL" >&2
fi

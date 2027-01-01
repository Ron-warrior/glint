#!/usr/bin/env bash
# Build glint's Android APK using the shared android-kit at the pinned commit
# (see scripts/android-kit.sh).
#
#   scripts/apk-build.sh --app glint [--rust-bin glint | --engine PATH]
#                        [--mode debug|release] [--out dist] [--api 29]
#
# android-kit does the engine copy, Gradle build, APK naming and .sha256 file.
# This wrapper keeps the glint-only parts:
#   - default NDK API 29 and the installed engine name libglint.so
#   - requires an engine (--rust-bin, --engine or an existing libglint.so)
#   - optional QNN HTP runtime staging when QNN_SDK_ROOT is set, using
#     scripts/stage-qnn.sh; without QNN_SDK_ROOT stale libQnn*.so and
#     libc++_shared.so files are removed from jniLibs so they are not packaged
#   - signing stays in android/app/build.gradle.kts: GLINT_KEYSTORE_FILE,
#     GLINT_KEYSTORE_PASSWORD, GLINT_KEY_ALIAS (default "glint"),
#     GLINT_KEY_PASSWORD; or GLINT_KEYSTORE_BASE64 via android-kit
#
# All other options from android-kit bin/apk-build.sh are accepted. Run it
# from the project root.
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(pwd)
ARGS=("$@")

has_api=0
has_engine=0
has_engine_name=0
for ((i = 0; i < ${#ARGS[@]}; i++)); do
    case "${ARGS[$i]}" in
        --api) has_api=1 ;;
        --rust-bin|--engine) has_engine=1 ;;
        --engine-name) has_engine_name=1 ;;
        -h|--help)
            awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"
            exit 0
            ;;
    esac
done

JNI="$ROOT/android/app/src/main/jniLibs/arm64-v8a"
if [ "$has_engine" -eq 0 ] && [ ! -f "$JNI/libglint.so" ]; then
    echo "no engine in $JNI/libglint.so (pass --rust-bin NAME or --engine PATH)" >&2
    exit 1
fi

# Keep the APK consistent: drop QNN libraries staged by an earlier build.
shopt -s nullglob
stale=("$JNI"/libQnn*.so "$JNI"/libc++_shared.so)
shopt -u nullglob
if [ "${#stale[@]}" -gt 0 ]; then
    rm -f "${stale[@]}"
    echo "qnn: removed ${#stale[@]} previously staged QNN libraries"
fi

QNN_TMP=""
cleanup() {
    if [ -n "$QNN_TMP" ]; then rm -rf "$QNN_TMP"; fi
}
trap cleanup EXIT

EXTRA=()
if [ -n "${QNN_SDK_ROOT:-}" ]; then
    STAGE_QNN="$HERE/stage-qnn.sh"
    [ -f "$STAGE_QNN" ] || { echo "QNN_SDK_ROOT is set but $STAGE_QNN is missing" >&2; exit 1; }
    QNN_TMP=$(mktemp -d)
    mkdir -p "$QNN_TMP/arm64-v8a"
    bash "$STAGE_QNN" "$QNN_SDK_ROOT" "$QNN_TMP/arm64-v8a"
    EXTRA+=(--prebuilt-jni "$QNN_TMP")
fi

[ "$has_api" -eq 1 ] || EXTRA+=(--api 29)
[ "$has_engine_name" -eq 1 ] || EXTRA+=(--engine-name glint)

bash "$HERE/android-kit.sh" apk-build.sh "${ARGS[@]}" "${EXTRA[@]}"

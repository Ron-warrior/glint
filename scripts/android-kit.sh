#!/usr/bin/env bash
# Run a script from the shared android-kit at the pinned tag.
#
#   android-kit.sh <script> [args...]
#   android-kit.sh dir
#
# <script> is one of version.sh, apk-build.sh, apk-verify.sh, apk-publish.sh,
# release-readiness.sh or keystore-from-env.sh. The kit is cached under
# ${ANDROID_KIT_CACHE:-${XDG_CACHE_HOME:-$HOME/.cache}/android-kit}/<pin>.
# Set ANDROID_KIT_DIR to use a local android-kit checkout instead (for example
# during kit development or tests).
set -euo pipefail

REF=v0.3.0
REPO=https://github.com/Ron-warrior/android-kit.git

usage() {
    echo "usage: android-kit.sh <version.sh|apk-build.sh|apk-verify.sh|apk-publish.sh|release-readiness.sh|keystore-from-env.sh> [args...]" >&2
    echo "       android-kit.sh dir" >&2
    exit 2
}

resolve_kit() {
    if [ -n "${ANDROID_KIT_DIR:-}" ]; then
        KIT_DIR=$ANDROID_KIT_DIR
    else
        local cache_root tmp got expected resolved
        cache_root=${ANDROID_KIT_CACHE:-${XDG_CACHE_HOME:-$HOME/.cache}/android-kit}
        KIT_DIR="$cache_root/$REF"
        if [ ! -f "$KIT_DIR/bin/apk-build.sh" ]; then
            resolved=$(git ls-remote "$REPO" "refs/tags/$REF" "refs/tags/$REF^{}")
            expected=$(printf '%s\n' "$resolved" | awk '$2 ~ /\^\{\}$/ {print $1}' | head -n 1)
            if [ -z "$expected" ]; then
                expected=$(printf '%s\n' "$resolved" | awk -v ref="refs/tags/$REF" '$2 == ref {print $1}' | head -n 1)
            fi
            if [ -z "$expected" ]; then
                echo "android-kit: tag $REF not found in $REPO" >&2
                exit 1
            fi
            mkdir -p "$cache_root"
            tmp=$(mktemp -d "$cache_root/.fetch.XXXXXX")
            git init -q "$tmp"
            git -C "$tmp" remote add origin "$REPO"
            git -C "$tmp" fetch -q --depth 1 origin "refs/tags/$REF"
            git -C "$tmp" checkout -q --detach FETCH_HEAD
            got=$(git -C "$tmp" rev-parse HEAD)
            if [ "$got" != "$expected" ]; then
                rm -rf "$tmp"
                echo "android-kit: tag $REF expected $expected, got $got" >&2
                exit 1
            fi
            rm -rf "$KIT_DIR"
            mv "$tmp" "$KIT_DIR"
        fi
    fi
    if [ ! -f "$KIT_DIR/bin/version.sh" ]; then
        echo "android-kit: no kit checkout at $KIT_DIR" >&2
        exit 1
    fi
}

if [ "${1:-}" = dir ]; then
    resolve_kit
    printf '%s\n' "$KIT_DIR"
    exit 0
fi

[ $# -ge 1 ] || usage
script=$1
shift
case "$script" in
    version.sh|apk-build.sh|apk-verify.sh|apk-publish.sh|release-readiness.sh|keystore-from-env.sh) ;;
    *) echo "android-kit: unknown script: $script" >&2; exit 2 ;;
esac
resolve_kit
exec bash "$KIT_DIR/bin/$script" "$@"

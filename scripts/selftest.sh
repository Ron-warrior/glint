#!/usr/bin/env bash
# Self-test for glint's android-kit wrappers. Needs no Android tools. It
# fetches the pinned android-kit tag when ANDROID_KIT_DIR is not set.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")" && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

for f in "$ROOT"/*.sh; do bash -n "$f"; done
echo "syntax ok"

# The wrapper resolves the pinned kit (from cache, network or ANDROID_KIT_DIR).
KIT=$(bash "$ROOT/android-kit.sh" dir)
[ -f "$KIT/bin/version.sh" ]
if [ -z "${ANDROID_KIT_DIR:-}" ]; then
    REF=$(sed -n 's/^REF=//p' "$ROOT/android-kit.sh" | head -n 1)
    RESOLVED=$(git -C "$KIT" ls-remote origin "refs/tags/$REF" "refs/tags/$REF^{}")
    EXPECTED=$(printf '%s\n' "$RESOLVED" | awk '$2 ~ /\^\{\}$/ {print $1}' | head -n 1)
    if [ -z "$EXPECTED" ]; then
        EXPECTED=$(printf '%s\n' "$RESOLVED" | awk -v ref="refs/tags/$REF" '$2 == ref {print $1}' | head -n 1)
    fi
    [ -n "$EXPECTED" ]
    [ "$(git -C "$KIT" rev-parse HEAD)" = "$EXPECTED" ]
fi
echo "android-kit pin ok"

cat > "$tmp/build.gradle.kts" <<'EOF'
android {
    defaultConfig {
        applicationId = "ai.glint.app"
        versionCode = 9
        versionName = "0.3.6"
    }
}
EOF
cat > "$tmp/build.gradle" <<'EOF'
android {
    defaultConfig {
        versionCode 12
        versionName "0.9.1"
    }
}
EOF
[ "$(bash "$ROOT/android-kit.sh" version.sh name "$tmp/build.gradle.kts")" = "0.3.6" ]
[ "$(bash "$ROOT/android-kit.sh" version.sh code "$tmp/build.gradle.kts")" = "9" ]
[ "$(bash "$ROOT/android-kit.sh" version.sh name "$tmp/build.gradle")" = "0.9.1" ]
[ "$(bash "$ROOT/android-kit.sh" version.sh code "$tmp/build.gradle")" = "12" ]
if bash "$ROOT/android-kit.sh" version.sh name "$tmp/nope" >/dev/null 2>&1; then
    echo "missing file did not fail" >&2
    exit 1
fi
bash "$ROOT/android-kit.sh" apk-publish.sh --help >/dev/null
echo "kit version/publish ok"

bash "$ROOT/apk-build.sh" --help | grep -q -- '--rust-bin'
echo "apk-build help ok"

# Wrapper option and QNN tests against a fake kit (records its arguments).
mkdir -p "$tmp/project/scripts" "$tmp/fakekit/bin" "$tmp/project/android/app/src/main/jniLibs/arm64-v8a"
cp "$ROOT/android-kit.sh" "$ROOT/apk-build.sh" "$ROOT/stage-qnn.sh" "$tmp/project/scripts/"
chmod +x "$tmp/project/scripts/"*.sh
cat > "$tmp/fakekit/bin/apk-build.sh" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
printf '%s\n' "$*" > "$FAKE_LOG"
prev=""
for a in "$@"; do
    if [ "$prev" = "--prebuilt-jni" ] && [ -d "$a" ]; then
        (cd "$a" && find . -type f | LC_ALL=C sort) > "$FAKE_JNI_LOG"
    fi
    prev=$a
done
EOF
cp "$tmp/fakekit/bin/apk-build.sh" "$tmp/fakekit/bin/version.sh"
cp "$tmp/fakekit/bin/apk-build.sh" "$tmp/fakekit/bin/apk-publish.sh"
cp "$tmp/fakekit/bin/apk-build.sh" "$tmp/fakekit/bin/keystore-from-env.sh"
chmod +x "$tmp/fakekit/bin/"*.sh
JNI="$tmp/project/android/app/src/main/jniLibs/arm64-v8a"

# No engine: fails before calling the kit.
if ( cd "$tmp/project" && ANDROID_KIT_DIR="$tmp/fakekit" FAKE_LOG="$tmp/args.log" \
        bash scripts/apk-build.sh --app glint >/dev/null 2>&1 ); then
    echo "missing engine did not fail" >&2
    exit 1
fi

# Engine pass-through with defaults, and stale QNN libraries removed when no SDK.
printf old > "$JNI/libQnnHtp.so"
printf old > "$JNI/libc++_shared.so"
printf engine > "$tmp/engine"
( cd "$tmp/project" && ANDROID_KIT_DIR="$tmp/fakekit" FAKE_LOG="$tmp/args.log" \
    bash scripts/apk-build.sh --app glint --mode release --engine "$tmp/engine" ) >/dev/null
grep -q -- '--app glint --mode release --engine' "$tmp/args.log"
grep -q -- '--api 29' "$tmp/args.log"
grep -q -- '--engine-name glint' "$tmp/args.log"
! grep -q -- '--prebuilt-jni' "$tmp/args.log"
[ ! -e "$JNI/libQnnHtp.so" ] && [ ! -e "$JNI/libc++_shared.so" ]

# Explicit --api/--engine-name are not overridden.
( cd "$tmp/project" && ANDROID_KIT_DIR="$tmp/fakekit" FAKE_LOG="$tmp/args.log" \
    bash scripts/apk-build.sh --app glint --engine "$tmp/engine" --api 31 --engine-name x ) >/dev/null
grep -q -- '--api 31' "$tmp/args.log"
! grep -q -- '--api 29' "$tmp/args.log"
! grep -q -- '--engine-name glint' "$tmp/args.log"

# QNN_SDK_ROOT stages into a temporary prebuilt jni folder passed to the kit.
mkdir -p "$tmp/sdk/lib/aarch64-android" "$tmp/sdk/lib/hexagon-v73/unsigned"
for f in libQnnHtp.so libQnnHtpPrepare.so libQnnHtpV73Stub.so; do printf q > "$tmp/sdk/lib/aarch64-android/$f"; done
printf q > "$tmp/sdk/lib/hexagon-v73/unsigned/libQnnHtpV73Skel.so"
printf stale > "$JNI/libQnnHtp.so"
( cd "$tmp/project" && ANDROID_KIT_DIR="$tmp/fakekit" FAKE_LOG="$tmp/args.log" \
    FAKE_JNI_LOG="$tmp/jni.log" QNN_SDK_ROOT="$tmp/sdk" \
    bash scripts/apk-build.sh --app glint --rust-bin glint ) >/dev/null
grep -q -- '--prebuilt-jni' "$tmp/args.log"
grep -q -- '--rust-bin glint' "$tmp/args.log"
grep -q './arm64-v8a/libQnnHtp.so' "$tmp/jni.log"
grep -q './arm64-v8a/libQnnHtpV73Skel.so' "$tmp/jni.log"
echo "apk-build wrapper ok"

echo "scripts selftest passed"

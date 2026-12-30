#!/usr/bin/env bash
# Self-test for glint's copy of the android-kit scripts: syntax checks and
# version parsing. Needs no Android tools.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")" && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

for f in "$ROOT"/*.sh; do bash -n "$f"; done
echo "syntax ok"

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

[ "$(bash "$ROOT/version.sh" name "$tmp/build.gradle.kts")" = "0.3.6" ]
[ "$(bash "$ROOT/version.sh" code "$tmp/build.gradle.kts")" = "9" ]
[ "$(bash "$ROOT/version.sh" name "$tmp/build.gradle")" = "0.9.1" ]
[ "$(bash "$ROOT/version.sh" code "$tmp/build.gradle")" = "12" ]
echo "version parse ok"

if bash "$ROOT/version.sh" name "$tmp/nope" >/dev/null 2>&1; then
    echo "missing file did not fail" >&2
    exit 1
fi
bash "$ROOT/apk-build.sh" --help >/dev/null
bash "$ROOT/apk-publish.sh" --help >/dev/null
echo "scripts selftest passed"

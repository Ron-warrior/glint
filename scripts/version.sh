#!/usr/bin/env bash
# Print the Android app version from app/build.gradle or app/build.gradle.kts.
#   version.sh name  <gradle file>   -> versionName (e.g. 0.3.5)
#   version.sh code  <gradle file>   -> versionCode (e.g. 7)
set -euo pipefail

[ $# -eq 2 ] || { echo "usage: version.sh name|code <gradle file>" >&2; exit 2; }
what=$1
file=$2
[ -f "$file" ] || { echo "no such file: $file" >&2; exit 1; }

case "$what" in
    name)
        line=$(grep -m1 -E '^[[:space:]]*versionName[[:space:]]*=?[[:space:]]*' "$file" || true)
        value=$(printf '%s\n' "$line" | sed -E 's/^[^=]*=//; s/^[^"]*"//; s/".*$//')
        ;;
    code)
        line=$(grep -m1 -E '^[[:space:]]*versionCode[[:space:]]*=?[[:space:]]*' "$file" || true)
        value=$(printf '%s\n' "$line" | sed -E 's/^[^=]*=//; s/[^0-9]//g')
        ;;
    *)
        echo "usage: version.sh name|code <gradle file>" >&2
        exit 2
        ;;
esac

[ -n "$value" ] || { echo "no version$([ "$what" = code ] && echo Code || echo Name) in $file" >&2; exit 1; }
printf '%s\n' "$value"

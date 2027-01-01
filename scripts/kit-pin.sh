#!/usr/bin/env bash
# Print the kit commits pinned by this repository.
#
#   scripts/kit-pin.sh            print both pins
#   scripts/kit-pin.sh ai-wire    print only the ai-wire pin
#   scripts/kit-pin.sh android-kit print only the android-kit pin
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)

ai_wire_pin() {
    local rev=""
    if [ -f "$ROOT/Cargo.lock" ]; then
        rev=$(grep -oE 'ai-wire\?rev=[0-9a-f]{40}' "$ROOT/Cargo.lock" | head -n 1 | cut -d= -f2 || true)
    fi
    if [ -z "$rev" ]; then
        for manifest in "$ROOT/Cargo.toml" "$ROOT/crates/glint/Cargo.toml"; do
            if [ -f "$manifest" ]; then
                rev=$(grep -A3 '^ai-wire[[:space:]]*=' "$manifest" | grep -oE 'rev[[:space:]]*=[[:space:]]*"[0-9a-f]{40}"' | head -n 1 | grep -oE '[0-9a-f]{40}' || true)
                if [ -n "$rev" ]; then
                    break
                fi
            fi
        done
    fi
    if [ -z "$rev" ]; then
        echo "kit-pin: could not find the ai-wire pin in Cargo.lock or Cargo.toml" >&2
        exit 1
    fi
    printf '%s\n' "$rev"
}

android_kit_pin() {
    local rev=""
    if [ -f "$ROOT/scripts/android-kit.sh" ]; then
        rev=$(grep -E '^REF=[0-9a-f]{40}$' "$ROOT/scripts/android-kit.sh" | head -n 1 | cut -d= -f2 || true)
    fi
    if [ -z "$rev" ]; then
        echo "kit-pin: could not find the android-kit pin in scripts/android-kit.sh" >&2
        exit 1
    fi
    printf '%s\n' "$rev"
}

case "${1:-}" in
    "")
        ai_rev=$(ai_wire_pin)
        android_rev=$(android_kit_pin)
        printf 'ai-wire %s\n' "$ai_rev"
        printf 'android-kit %s\n' "$android_rev"
        ;;
    ai-wire) ai_wire_pin ;;
    android-kit) android_kit_pin ;;
    *) echo "usage: scripts/kit-pin.sh [ai-wire|android-kit]" >&2; exit 2 ;;
esac

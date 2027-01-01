# SPDX-License-Identifier: Apache-2.0
set -eu
cd "$(dirname "$0")"
temp=${TMPDIR:-/tmp}
. ./checks/common.sh
if [ -z "${BLOOD_TTS_LAB:-}" ] && command -v blood >/dev/null; then
    # A standalone build needs the compiler, not the development lab.
    BLOOD=$(command -v blood)
    work=$(mktemp -d "$temp/blood-tts.XXXXXXXX")
    trap 'rm -rf "$work"' EXIT
    export XDG_CACHE_HOME="$work/cache" TMPDIR="$work/tmp"
    mkdir -p "$TMPDIR"
else
    need "$BLOOD"
    scratch
fi
mkdir -p out
case ${1:-} in
    '')
        "$BLOOD" build app.main -o out/blood-tts
        folder=${BLOOD_TTS_MODEL:-models/kitten}
        if [ -f "$folder/kitten_tts_2_nano_en.safetensors" ]; then
            if [ -w "$folder" ]; then
                out/blood-tts --model "$folder" --prepare
            else
                echo 'Model folder is read-only; skipping optional speech.pack.' >&2
            fi
        fi ;;
    examples)
        # Compile each client as an app with just the public library dependency.
        mkdir -p "$work/src/app"
        cp -R voice "$work/src/"
        cp workspace.blood package.lock "$work/src/"
        cp app/package.blood "$work/src/app/"
        for file in examples/*.blood; do
            name=$(basename "$file" .blood)
            cp "$file" "$work/src/app/"
            (cd "$work/src" && "$BLOOD" build "app.$name.main" -o "$ROOT/out/$name")
        done ;;
    *) echo 'Use sh build.sh or sh build.sh examples.' >&2; exit 2 ;;
esac

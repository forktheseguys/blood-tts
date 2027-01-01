# SPDX-License-Identifier: Apache-2.0
set -eu
cd "$(dirname "$0")/.."
. ./checks/common.sh
export SOUND_MODEL="$MODEL/kitten_tts_2_nano_en.safetensors"
need "$BLOOD" "$PY" "$SOUND_MODEL" tests/fixtures.lock
for tool in "$BLOOD" "$PY"; do
    [ -x "$tool" ] || { echo "Missing executable: $tool" >&2; exit 2; }
done
SOUND_FIXTURES=$("$PY" tests/net-sound.py files "$LAB")
export SOUND_FIXTURES
case ${1:-} in
    lint) lint; sh checks/origin.sh ;;
    tests|check)
        mkdir -p "$TMPDIR" "$LAB/work/net-sound"
        work=$(mktemp -d "$LAB/work/net-sound/run.XXXXXXXX")
        trap 'rm -rf "$work"' EXIT
        export XDG_CACHE_HOME="$work/cache" BLOOD_THREADS=8
        if [ "$1" = tests ]; then
            "$BLOOD" test --release --timeout=150 voice/net/sound_tests.blood voice/net/spectrum_tests.blood \
                voice/net/source_tests.blood
        else
            "$BLOOD" build app.stages_sound.main -o "$work/stages"
            "$PY" -u tests/net-sound.py check "$work"
        fi
        ;;
    *) echo "Use lint, tests or check." >&2; exit 2 ;;
esac

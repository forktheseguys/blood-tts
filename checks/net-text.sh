# SPDX-License-Identifier: Apache-2.0
set -eu
cd "$(dirname "$0")/.."
. ./checks/common.sh
need "$BLOOD" "$PY" "$MODEL/kitten_tts_2_nano_en.safetensors" \
    "$MODEL/g2p/g2p_bart_en_us/model.safetensors"
export BLOOD_TTS_LAB="$LAB"
"$PY" tests/net-text.py preflight
case ${1:-} in
    lint) lint; sh checks/origin.sh ;;
    tests|check)
        mkdir -p "$TMPDIR" "$LAB/work/net-text"
        work=$(mktemp -d "$LAB/work/net-text/run.XXXXXXXX")
        trap 'rm -rf "$work"' EXIT
        export XDG_CACHE_HOME="$work/cache" BLOOD_THREADS=8
        if [ "$1" = tests ]; then
            "$BLOOD" test --release --timeout=150 voice/net/attention_tests.blood voice/net/duration_tests.blood \
                voice/net/textside_tests.blood voice/net/letters_tests.blood
        else
            "$BLOOD" build app.stages_text.main -o "$work/stages"
            "$PY" tests/net-text.py "$work"
        fi ;;
    *) echo "Use lint, tests or check." >&2; exit 2 ;;
esac

# SPDX-License-Identifier: Apache-2.0
set -eu
cd "$(dirname "$0")/.."
. ./checks/common.sh
first_inputs
need docs/kernels.json docs/STREAM.md voice/early_tests.blood \
    tools/measure.py tools/calibrate.py tools/texts.json tools/early_sound.py tests/early.py tests/early.tsv
case ${1:-} in
    lint)
        sh -n checks/early-sound.sh
        "$PY" -m py_compile tests/early.py tests/polling.py tests/session.py
        exec sh checks/session.sh lint ;;
    tests)
        scratch
        export BLOOD_TTS_TEST_WORK="$work" BLOOD_THREADS=8 BLOOD_NO_VERDICT_CACHE=1
        "$BLOOD" test --release --timeout=150 --show-output voice/early_tests.blood ;;
    check)
        mkdir -p "$TMPDIR" "$LAB/work/early-sound"
        work=$(mktemp -d "$LAB/work/early-sound/run.XXXXXXXX")
        trap 'rm -rf "$work"' EXIT
        export XDG_CACHE_HOME="$work/cache" BLOOD_THREADS=8 BLOOD_TTS_MODEL="$work/model"
        BLOOD_TTS_BASE_URL="file://$MODEL" sh tools/get-model.sh "$work/model"
        "$BLOOD" build app.main -o "$work/blood-tts"
        "$PY" tests/early.py instrument "$work"
        (cd "$work/src" && "$BLOOD" build app.main -o "$work/trace")
        PYTHONPATH="$ROOT/tools" "$PY" -P tests/early.py check "$work" ;;
    *) echo 'Use lint, tests or check.' >&2; exit 2 ;;
esac

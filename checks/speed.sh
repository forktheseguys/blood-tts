# SPDX-License-Identifier: Apache-2.0
set -eu
cd "$(dirname "$0")/.."
. ./checks/common.sh
first_inputs
need docs/ORIGIN.md tests/speed.py tests/audio.json tools/measure.py tools/texts.json tools/calibrate.py
grep -Fxq '## Speed' docs/ORIGIN.md || { echo 'Missing speed origin.' >&2; exit 1; }
case ${1:-} in
    lint)
        sh -n checks/speed.sh
        "$PY" -m py_compile tests/speed.py
        exec sh checks/early-sound.sh lint ;;
    tests)
        scratch
        export BLOOD_THREADS=8 BLOOD_NO_VERDICT_CACHE=1 BLOOD_TTS_TEST_WORK="$work"
        "$BLOOD" test --release --timeout=150 --show-output voice/files_tests.blood voice/tensors_tests.blood voice/styles_tests.blood \
            voice/net/team_tests.blood \
            voice/net/lstm_tests.blood voice/net/conv_tests.blood voice/net/norm_tests.blood \
            voice/net/weights_tests.blood voice/net/spectrum_tests.blood voice/net/sound_tests.blood ;;
    check|executable)
        # The final gate also runs both network checks via the integrations.
        if [ "$1" = check ]; then
            sh checks/net-text.sh check
            sh checks/net-sound.sh check
        fi
        scratch
        export BLOOD_THREADS=8 BLOOD_TTS_MODEL="$work/model"
        BLOOD_TTS_BASE_URL="file://$MODEL" sh tools/get-model.sh "$work/model"
        "$BLOOD" build app.main -o "$work/blood-tts"
        PYTHONPATH="$ROOT/tools" "$PY" -P tests/speed.py "$work" "$BLOOD" ;;
    *) echo 'Use lint, tests or check.' >&2; exit 2 ;;
esac

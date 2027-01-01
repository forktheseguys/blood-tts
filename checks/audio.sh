# SPDX-License-Identifier: Apache-2.0
set -eu
cd "$(dirname "$0")/.."
. ./checks/common.sh
first_inputs
PYTHONPATH="$ROOT/tools" "$PY" -P tools/audio.py preflight
case ${1:-} in
    lint)
        sh -n checks/audio.sh
        "$PY" -m py_compile tools/audio.py tests/audio_tests.py
        exec sh checks/first-sentence.sh lint
        ;;
    tests)
        PYTHONPATH="$ROOT/tools" "$PY" -P tests/audio_tests.py
        exec sh checks/all.sh text
        ;;
    check) exec sh checks/all.sh sound ;;
    *) echo 'Use lint, tests or check.' >&2; exit 2 ;;
esac

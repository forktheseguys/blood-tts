# SPDX-License-Identifier: Apache-2.0
set -eu
export LC_ALL=C.UTF-8
cd "$(dirname "$0")/.."
lab=${BLOOD_TTS_LAB:-$HOME/Projects/blood-tts-lab}
python=$lab/py/venv/bin/python
if [ ! -x "$python" ]; then
    echo "Missing executable: $python" >&2
    exit 2
fi
export XDG_CACHE_HOME=${XDG_CACHE_HOME:-$PWD/.blood-cache/oracle}
export TMPDIR=${TMPDIR:-$PWD/.blood-cache/oracle/tmp}
export PYTHONPATH=$PWD/tools/oracle
export PYTHONPYCACHEPREFIX=${PYTHONPYCACHEPREFIX:-$XDG_CACHE_HOME/python}
mkdir -p "$XDG_CACHE_HOME" "$TMPDIR"
"$python" tools/oracle/common.py
case ${1:-} in
    lint)
        sh -n checks/oracle.sh
        for f in tools/oracle/*.py tests/oracle_tests.py checks/oracle.sh; do
            [ "$(head -n 1 "$f")" = '# SPDX-License-Identifier: Apache-2.0' ] || exit 1
        done
        "$python" -m compileall -q tools/oracle tests/oracle_tests.py
        for term in ALBERT BART LSTM gelu_new F0 Hann reflect replicate 'ties to even' 'window envelope'; do
            grep -q "$term" docs/MODEL.md || { echo "Missing model rule: $term" >&2; exit 1; }
        done
        ;;
    tests) exec "$python" -P tests/oracle_tests.py ;;
    check) exec "$python" tools/oracle/verify.py ;;
    *) echo 'usage: sh checks/oracle.sh lint|tests|check' >&2; exit 2 ;;
esac

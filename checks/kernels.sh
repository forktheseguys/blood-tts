# SPDX-License-Identifier: Apache-2.0
set -eu
cd "$(dirname "$0")/.."
. ./checks/common.sh
need "$BLOOD" "$PY"
case ${1:-} in
    lint) lint; sh checks/origin.sh ;;
    tests|check)
        mkdir -p "$TMPDIR" "$LAB/work/kernels"
        work=$(mktemp -d "$LAB/work/kernels/run.XXXXXXXX")
        trap 'rm -rf "$work"' EXIT
        export XDG_CACHE_HOME="$work/cache" BLOOD_THREADS=8
        if [ "$1" = tests ]; then
            # Keep future model/fixture suites out of this synthetic gate.
            "$BLOOD" test --release --timeout=150 voice/net/conv_tests.blood voice/net/lstm_tests.blood \
                voice/net/math_tests.blood voice/net/norm_tests.blood \
                voice/net/team_tests.blood voice/net/weights_tests.blood
        else
            "$BLOOD" build app.bench.main -o "$work/bench"
            "$PY" tests/kernels.py "$work/bench"
        fi
        ;;
    *) echo "Use lint, tests or check." >&2; exit 2 ;;
esac

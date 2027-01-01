# SPDX-License-Identifier: Apache-2.0
set -eu
cd "$(dirname "$0")/.."
. ./checks/common.sh
export LC_ALL=C.UTF-8
need "$BLOOD" "$PY" tests/readings.tsv tests/splits.tsv
for tool in "$BLOOD" "$PY"; do
    [ -x "$tool" ] || { echo "Cannot execute: $tool" >&2; exit 2; }
done
mkdir -p "$TMPDIR" "$LAB/work/normalize"
work=$(mktemp -d "$LAB/work/normalize/check.XXXXXXXX")
trap 'rm -rf "$work"' EXIT
export XDG_CACHE_HOME="$work/cache"
case ${1:-} in
    lint)
        sh checks/origin.sh
        "$BLOOD" check voice.text
        "$BLOOD" lint
        ;;
    tests)
        BLOOD_NO_VERDICT_CACHE=1 "$BLOOD" test --release --timeout=150 --show-output voice.text -k 'normalize:'
        ;;
    check) "$PY" tests/normalize.py ;;
    *) echo 'Use lint, tests or check.' >&2; exit 2 ;;
esac

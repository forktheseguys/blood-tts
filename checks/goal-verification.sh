# SPDX-License-Identifier: Apache-2.0
# Verify installed inputs and published evidence as well as the release gates.
set -eu
cd "$(dirname "$0")/.."
. ./checks/common.sh
first_inputs
product_inputs
need tests/corpus.txt tests/phonemes.tsv tests/heteronyms.tsv tests/pronunciations.tsv \
    tests/audio.json "$MODEL/g2p/cmu_misaki_us.json"
PYTHONPATH="$ROOT/tools" "$PY" -P tools/audio.py preflight
case ${1:-} in
    lint)
        sh -n checks/goal-verification.sh
        sh checks/speed.sh lint
        exec sh checks/product.sh lint ;;
    tests) exec sh checks/speed.sh tests ;;
    check)
        # The audio suite runs both integrations, including each locked network
        # check once. Speed's additional executable tests use a private build.
        (sh checks/audio.sh tests && sh checks/speed.sh executable) & text=$!
        sh checks/audio.sh check & sound=$!
        sh checks/early-sound.sh check & early=$!
        (sh checks/product.sh check && sh checks/session.sh check) & product=$!
        status=0
        for job in "$text" "$sound" "$early" "$product"; do wait "$job" || status=$?; done
        exit "$status" ;;
    *) echo 'Use lint, tests or check.' >&2; exit 2 ;;
esac

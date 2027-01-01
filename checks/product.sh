# SPDX-License-Identifier: Apache-2.0
set -eu
cd "$(dirname "$0")/.."
. ./checks/common.sh
first_inputs
product_inputs
case ${1:-} in
    lint)
        sh -n checks/product.sh
        sh -n checks/all.sh
        sh -n build.sh
        "$PY" -m py_compile tests/product.py tests/product_docs.py
        lint
        sh checks/origin.sh ;;
    tests)
        scratch
        export BLOOD_THREADS=8 BLOOD_NO_VERDICT_CACHE=1 BLOOD_TTS_TEST_WORK="$work"
        "$BLOOD" test --release --timeout=150 voice/net/conv_tests.blood voice/net/norm_tests.blood \
            voice/net/source_tests.blood ;;
    check) exec sh checks/all.sh product ;;
    *) echo 'Use lint, tests or check.' >&2; exit 2 ;;
esac

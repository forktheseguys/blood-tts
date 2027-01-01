# SPDX-License-Identifier: Apache-2.0
set -eu
cd "$(dirname "$0")/.."
. ./checks/common.sh
case ${1:-} in
    lint)
        first_inputs
        lint
        sh checks/origin.sh
        sh -n checks/all.sh
        sh -n checks/first-sentence.sh
        sh checks/oracle.sh lint
        sh checks/baseline.sh lint
        ;;
    tests) exec sh checks/all.sh text ;;
    check) exec sh checks/all.sh sound ;;
    *) echo 'Use lint, tests or check.' >&2; exit 2 ;;
esac

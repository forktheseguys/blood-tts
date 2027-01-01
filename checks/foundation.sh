# SPDX-License-Identifier: Apache-2.0
set -eu
cd "$(dirname "$0")/.."
. ./checks/common.sh
need "$BLOOD" "$PY"
case ${1:-} in
    lint) ;;
    tests|check)
        need "$MODEL/kitten_tts_2_nano_en.safetensors" "$MODEL/voices_en.npz" \
             "$MODEL/config.json" "$MODEL/vocab.json" "$MODEL/g2p/g2p_bart_en_us/model.safetensors"
        if [ "$1" = check ]; then
            need "$MODEL/g2p/cmu_misaki_us.json" "$MODEL/g2p/g2p_bart_en_us/config.json"
        fi
        ;;
    *) echo "Use lint, tests or check." >&2; exit 2 ;;
esac
case $1 in
    lint)
        lint
        sh checks/origin.sh
        ;;
    tests)
        scratch
        "$PY" tests/foundation.py origin "$work"
        # A failed assertion can bypass a Blood defer. The shell still owns
        # and removes the parent of all test-generated files.
        BLOOD_TTS_TEST_WORK="$work" "$BLOOD" test --release --timeout=150 voice
        ;;
    check)
        scratch
        sh build.sh
        "$PY" tests/foundation.py out/blood-tts "$MODEL" "$work"
        sh tests/get-model.sh "$MODEL" "$work"
        credit() {
            grep -Fq "$2" "$1" || { echo "Missing '$2' in $1." >&2; exit 1; }
        }
        credit LICENSE 'Version 2.0, January 2004'
        credit LICENSE 'END OF TERMS AND CONDITIONS'
        grep -Fxq 'Copyright 2026 The blood-tts authors' NOTICE || {
            echo "Missing author credit in NOTICE." >&2; exit 1
        }
        credit THIRD-PARTY.md KittenML
        credit THIRD-PARTY.md 'Copyright (c) 2026 Anomaly'
        credit docs/ORIGIN.md KittenML
        sh checks/origin.sh
        ;;
esac

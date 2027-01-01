# SPDX-License-Identifier: Apache-2.0
set -eu
cd "$(dirname "$0")/.."
. ./checks/common.sh
need "$BLOOD" "$PY" "$MODEL/vocab.json" "$MODEL/g2p/cmu_misaki_us.json" \
     "$LAB/fixtures/lexicon-149be519d9a6.tags" data/english.lex tests/corpus.txt tests/phonemes.tsv tests/heteronyms.tsv tests/readings.tsv tests/splits.tsv tests/pronunciations.tsv
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
mkdir -p "$TMPDIR" "$LAB/work/lexicon"
work=$(mktemp -d "$LAB/work/lexicon/test.XXXXXXXX")
trap 'rm -rf "$work"' EXIT
export XDG_CACHE_HOME="$work/cache"

case ${1:-} in
    lint)
        "$BLOOD" check
        "$BLOOD" lint
        "$PY" - <<'PY'
from pathlib import Path
for p in [*Path('voice/text').glob('*.blood'), Path('checks/lexicon.sh'),
          Path('tests/lexicon.py'), Path('tools/lexicon.py'), Path('tools/phonemes.py')]:
    prefix = '//' if p.suffix == '.blood' else '#'
    assert p.read_text().startswith(prefix + ' SPDX-License-Identifier: Apache-2.0\n'), p
PY
        sh checks/origin.sh
        ;;
    tests)
        export BLOOD_TTS_LEX_RESULTS="$work/actual"
        BLOOD_NO_VERDICT_CACHE=1 "$BLOOD" test --release --timeout=150 voice.text --show-output
        "$PY" tests/lexicon.py compare "$work"
        ;;
    check) "$PY" tests/lexicon.py dictionary "$work" ;;
    *) echo 'Use lint, tests or check.' >&2; exit 2 ;;
esac

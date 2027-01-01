# SPDX-License-Identifier: Apache-2.0
"""One-off oracle generation on D4 text; no second normalization pass."""
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
LAB = Path(os.environ.get('BLOOD_TTS_LAB') or Path.home() / 'Projects/blood-tts-lab')
MODEL = LAB / 'model/kitten'
os.environ.update(HF_HOME=str(LAB / 'caches/hf'), HF_HUB_OFFLINE='1', HF_HUB_DISABLE_PROGRESS_BARS='1')
sys.path.insert(0, str(LAB / 'sources/KittenTTS'))


def main():
    from kittenml.kittentts2_tiny.frontend.english import EnglishG2P
    front = EnglishG2P(json.loads((MODEL / 'vocab.json').read_text()), str(MODEL / 'g2p'))
    rows = []
    for sentence in (ROOT / 'tests/corpus.txt').read_text().splitlines():
        result = front(sentence, normalise=False)
        assert result.text == sentence and not result.skipped
        rows.append(f'{sentence}\t{result.phonemes}\n')
    (ROOT / 'tests/phonemes.tsv').write_text(''.join(rows), encoding='utf8')


if __name__ == '__main__':
    main()

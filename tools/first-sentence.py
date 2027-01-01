# SPDX-License-Identifier: Apache-2.0
"""One-off generation of the end-to-end text and duration fixture (offline)."""
import json
import os
from pathlib import Path
import sys

lab = Path(os.environ.get('BLOOD_TTS_LAB') or Path.home() / 'Projects/blood-tts-lab')
sys.path.insert(0, str(lab / 'sources/KittenTTS'))
os.environ.update(HF_HOME=str(lab / 'caches/hf'), HF_HUB_OFFLINE='1')
from kittenml.kittentts2_tiny.model import KittenTTS2Tiny

sentences = [
    'Hello there.', 'Wait!', 'Where is my red hat?', 'Please put the blue bowl by the window.',
    'The glass fell twice.', 'Someone moved the piano.', 'Did you hear the owl last night?',
    'Go on.', 'Take your time.', 'Bring tea.', 'Why not?', 'The apple fell on the grass.',
    'She paid $5.99.', 'Call me at 3:45pm.', 'I have 12 cats.', 'The FBI found it.',
    'We live in a yellow house.', 'The wind is cold today.', 'Dr. Smith came home.',
    'Meet me in Qzxurponk.',
]
model = KittenTTS2Tiny(str(lab / 'model/kitten'), backend='torch', device='cpu', threads=1)
with Path('tests/first-sentence.json').open('w') as out:
    rows = []
    for i, text in enumerate(sentences):
        key = ['eleanor', 'iris', 'max', 'otis'][i % 4]
        speed = [1., 1.3, .8][i % 3]
        phones, = model.phonemize(text, 'en')
        ids = model._tokens(phones)
        style = model._pack('en', key)[min(len(ids)-1, 509)][None]
        wave, durations = model._run('en', ids, style, speed)
        assert len(wave) == 600 * sum(durations)
        rows.append(dict(text=text, key=key, speed=speed, phones=phones, durations=durations.tolist()))
    out.write('[\n' + ',\n'.join(json.dumps(row, ensure_ascii=False) for row in rows) + '\n]\n')

# SPDX-License-Identifier: Apache-2.0
"""Paths and the on-disk contract. Preflight needs only the standard library."""
import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
LOCK = REPO / 'tests/fixtures.lock'
LAB = Path(os.environ.get('BLOOD_TTS_LAB') or Path.home() / 'Projects/blood-tts-lab').resolve()
MODEL = LAB / 'model/kitten'
NAME = 'kitten_tts_2_nano_en'
GRAPH = LAB / 'sources/kitten-hf' / (NAME + '.onnx')
PRODUCT = MODEL / (NAME + '.safetensors')
KITTEN = LAB / 'sources/KittenTTS'
TINY = KITTEN / 'kittenml/kittentts2_tiny'
INPUTS = (GRAPH, PRODUCT, MODEL / 'config.json', MODEL / 'voices_en.npz', MODEL / 'vocab.json',
          MODEL / 'g2p/cmu_misaki_us.json', MODEL / 'g2p/g2p_bart_en_us/config.json',
          MODEL / 'g2p/g2p_bart_en_us/model.safetensors',
          TINY.parent / '__init__.py', TINY.parent / 'preprocess.py', TINY.parent / 'repo.py',
          TINY / '__init__.py', TINY / 'model.py', TINY / 'torch_model.py',
          TINY / 'networks/__init__.py', TINY / 'networks/modules.py',
          TINY / 'networks/istftnet_mini_2.py', TINY / 'networks/custom_stft.py',
          TINY / 'frontend/__init__.py', TINY / 'frontend/english.py')
STAGES = ('albert', 'text', 'prosody', 'unrounded', 'durations', 'f0', 'energy',
          'coarse', 'source', 'spectrum', 'gen0', 'gen1', 'waveform')

for key in ('XDG_CACHE_HOME', 'TMPDIR'):
    if not os.environ.get(key):
        cache = REPO / '.blood-cache/oracle'
        cache.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(cache)
os.environ['HF_HOME'] = str(LAB / 'caches/hf')
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['HF_HUB_DISABLE_PROGRESS_BARS'] = '1'
sys.path.insert(0, str(KITTEN))


def require(path):
    if not path.is_file():
        print(f'Missing file: {path}', file=sys.stderr)
        raise SystemExit(2)


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def inputs():
    return {str(p.relative_to(LAB)): digest(p) for p in INPUTS}


def preflight(build=False):
    for path in INPUTS:
        require(path)
    if build:
        return
    require(LOCK)
    lock = json.loads(LOCK.read_text())
    if set(lock['inputs']) != {str(p.relative_to(LAB)) for p in INPUTS}:
        raise ValueError('The lock does not cover the expected LAB inputs')
    if any(Path(name).name != name or name == '..' for name in (lock['id'], *lock['files'])):
        raise ValueError('Expected basenames in fixtures.lock')
    root = LAB / 'fixtures' / lock['id']
    for name in lock['files']:
        require(root / name)
    return root, lock


def work():
    directory = LAB / 'work/oracle'
    directory.mkdir(exist_ok=True, parents=True)
    return directory


def sentences():
    return json.loads((HERE / 'sentences.json').read_text())


def filename(index):
    return f's{index:02}.safetensors'


def tokens(phonemes):
    vocab = json.loads((MODEL / 'vocab.json').read_text())
    return [0, *(vocab[c] for c in phonemes), 10, 0]


if __name__ == '__main__':
    preflight()

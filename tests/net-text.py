# SPDX-License-Identifier: Apache-2.0
"""Run the Blood stages on locked inputs. The program never sees expected outputs."""
import json
import math
import os
from pathlib import Path
import subprocess
import sys

LAB = Path(os.environ['BLOOD_TTS_LAB'])
MODEL = LAB / 'model/kitten'
LOCK = json.loads(Path('tests/fixtures.lock').read_text())
FIXTURES = LAB / 'fixtures' / LOCK['id']
SENTENCES = sorted(FIXTURES / f for f in LOCK['files'] if f.startswith('s') and f.endswith('.safetensors'))
WEIGHTS = {'torch': MODEL / 'kitten_tts_2_nano_en.safetensors',
           'onnx': FIXTURES / 'onnx-weights.safetensors'}
BART = FIXTURES / 'bart.safetensors'
STAGES = {'albert': 768, 'text': 256, 'prosody': 384, 'durations': 1}

for file in [BART, WEIGHTS['onnx'], *SENTENCES]:
    if not file.is_file():
        print(f'Missing required file: {file}', file=sys.stderr)
        sys.exit(2)
if sys.argv[1] == 'preflight':
    sys.exit(0)

import numpy as np
from safetensors import safe_open

WORK = Path(sys.argv[1])


def run(threads, *args):
    return subprocess.check_output([WORK / 'stages', *args],
                                   env=dict(os.environ, BLOOD_THREADS=str(threads)))


def check_words():
    with safe_open(BART, framework='numpy') as src:
        words = src.keys()
        assert len(words) >= 30
        expected = [bytes(src.get_tensor(w).astype('uint8')).decode() for w in words]
    for threads in (1, 4, 8):
        result = run(threads, 'words', MODEL / 'g2p/g2p_bart_en_us/model.safetensors', *words)
        guesses = result.decode().splitlines()
        assert len(guesses) == len(words)
        for word, want, got in zip(words, expected, guesses):
            assert got == want, (word, want, got)
    print(f'{len(words)} exact BART pronunciations at 1/4/8 threads', flush=True)


class StageMismatch(AssertionError):
    """Only a numerical disagreement counts as a successful negative control."""


def compare(path, engine, result):
    scores = {}
    with safe_open(path, framework='numpy') as src:
        for stage in STAGES:
            ref = src.get_tensor(f'{engine}.{stage}').astype('float64')
            got = result[stage]
            assert got.shape == ref.shape and np.isfinite(got).all(), (path, stage)
            if stage == 'durations':
                assert (got >= 1).all(), (path, engine, got)
                raw = src.get_tensor(f'{engine}.unrounded').astype('float64')
                for i in np.flatnonzero(got != ref):
                    record = (path.stem, engine, i, raw[i], got[i], ref[i])
                    assert abs(got[i] - ref[i]) == 1 and abs(raw[i] % 1 - 0.5) <= 0.001, record
                    print('Rounding border:', record)
                continue
            error = np.square(got - ref).sum()
            db = 300 if error == 0 else 10 * math.log10(np.square(ref).sum() / error)
            limit = min(60, float(src.get_tensor('floor.' + stage)[0]) - 6)
            if not db >= limit:
                raise StageMismatch(path.stem, engine, stage, db, limit)
            scores[stage] = round(db, 2)
    return scores


def check_models():
    requests = []
    assert len(SENTENCES) >= 12
    for path in SENTENCES:
        with safe_open(path, framework='numpy') as src:
            requests.append(dict(ids=src.get_tensor('ids').astype(int).tolist(),
                                 style=src.get_tensor('style').tolist(),
                                 speed=float(src.get_tensor('speed')[0])))
    (WORK / 'inputs').write_text(json.dumps(requests))
    for engine, weights in WEIGHTS.items():
        for threads in (4, 1, 8):
            run(threads, 'plans', weights, str(threads), WORK)
            for i, (path, inputs) in enumerate(zip(SENTENCES, requests)):
                output = WORK / f'rows{i}'
                baseline = WORK / f'baseline{i}'
                if threads != 4:
                    assert output.read_bytes() == baseline.read_bytes(), (path, engine, threads)
                    output.unlink()  # A later run must supply fresh bytes for every input.
                    continue
                output.rename(baseline)
                data = np.fromfile(baseline, dtype='<f4')
                n = len(inputs['ids'])
                result = {}
                offset = 0
                for stage, width in STAGES.items():
                    end = offset + n * width
                    shape = (n, width) if width > 1 else (n,)
                    result[stage] = data[offset:end].reshape(shape)
                    offset = end
                assert offset == len(data)
                scores = compare(path, engine, result)
                print(path.stem, engine, scores, flush=True)
                if engine == 'torch':
                    try:
                        compare(path, 'onnx', result)
                    except StageMismatch as mismatch:
                        print('Product vs ONNX correctly rejected:', mismatch)
                    else:
                        raise AssertionError('Wrong weights passed the ONNX comparison')
        print(engine, 'all stage bytes identical at 1/4/8 threads', flush=True)


check_words()
check_models()

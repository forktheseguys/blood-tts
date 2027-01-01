# SPDX-License-Identifier: Apache-2.0
"""Compare only against stored, time-first KittenML traces. No synthesis runtime in Python."""
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys

lock = json.loads(Path('tests/fixtures.lock').read_text())
cases = sorted(n for n in lock['files'] if re.fullmatch(r's\d+\.safetensors', n))
if len(cases) < 12:
    raise SystemExit('Incomplete fixture lock')
if sys.argv[1] == 'files':
    folder = Path(sys.argv[2]) / 'fixtures' / lock['id']
    for name in ['onnx-weights.safetensors', *cases]:
        if not (folder / name).is_file():
            print('Missing required file:', folder / name, file=sys.stderr)
            sys.exit(2)
    print(folder)
    sys.exit(0)

import numpy as np
from safetensors import safe_open

# Same 80 filters, 1024-sample periodic Hann and -80 dB floor as tools/early_sound.py.
edges = 700 * (np.geomspace(1, 1 + 12000/700, 82) - 1)
ramp = np.linspace(0, 12000, 513) - edges[:, None]
filters = np.maximum(0, np.minimum(ramp[:-2] / np.diff(edges)[:-1, None],
                                   -ramp[2:] / np.diff(edges)[1:, None]))


def mel(x):
    windows = np.lib.stride_tricks.sliding_window_view(np.pad(x, 512, mode='reflect'), 1024)[::240]
    return np.abs(np.fft.rfft(windows * np.hanning(1025)[:-1])) ** 2 @ filters.T


def compare(reference, value):
    power = mel(reference)
    floor = power.max() * 1e-8
    delta = np.log10(np.maximum(power, floor)) - np.log10(np.maximum(mel(value), floor))
    level = 10 * math.log10(np.mean(np.square(value, dtype=float)) / np.mean(np.square(reference, dtype=float)))
    return 10 * np.abs(delta).mean(), level


def db(reference, value):
    error = np.sum(np.square(reference - value, dtype=float))
    return 300 if not error else 10 * math.log10(np.sum(np.square(reference, dtype=float)) / error)


def verify(work, engine, name, trace):
    label = engine + '.' + name
    n = 600 * int(trace.get_tensor(engine + '.durations').sum())
    metrics = {}
    failures = []

    def output(stage):
        raw = np.fromfile(work / (name + '.' + stage), dtype='<f4')
        if not np.isfinite(raw).all():
            raise ValueError(f'{label} {stage}: non-finite result')
        return raw

    for stage in ('f0', 'energy', 'coarse', 'waveform'):
        raw = output(stage)
        reference = trace.get_tensor(engine + '.' + stage)
        value = raw.reshape(reference.shape)
        floor = float(trace.get_tensor('floor.' + stage)[0])
        required = min(40 if stage == 'waveform' else 60, floor - 6)
        metrics[stage] = db(reference, value)
        if not metrics[stage] >= required:
            failures.append(f'{stage} below {required}')
        if stage == 'waveform':
            if value.size != n:
                raise ValueError(f'{label}: expected {n}, got {value.size}')
            metrics['mel'] = compare(reference, value)[0]
            if not metrics['mel'] <= .1:
                failures.append('mel')
            seeded = output('seeded')
            if seeded.size != n:
                raise ValueError(f'{label} seeded: expected {n}, got {seeded.size}')
            dist, level = compare(reference, seeded)
            metrics.update(seed_mel=dist, seed_level=level)
            if not (dist <= .5 and abs(level) <= .2):
                failures.append('seeded')
    print(label, ' '.join(f'{k}={v:.5f}' for k, v in metrics.items()), *failures)
    return not failures


work = Path(sys.argv[2])
folder = Path(os.environ['SOUND_FIXTURES'])
ok = True
for engine, weights in [('torch', os.environ['SOUND_MODEL']), ('onnx', folder / 'onnx-weights.safetensors')]:
    subprocess.run([work / 'stages', weights, folder, engine, work, *cases], check=True)
    for name in cases:
        with safe_open(folder / name, framework='numpy') as trace:
            ok &= verify(work, engine, name, trace)
if not ok:
    raise SystemExit('Sound comparison failed')

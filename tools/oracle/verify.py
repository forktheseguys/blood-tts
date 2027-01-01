# SPDX-License-Identifier: Apache-2.0
"""The acceptance path is read-only: verify all bytes, then replay s05."""
import json
from hashlib import sha256

import numpy as np
from safetensors.numpy import load_file

import common


def hashes(directory, expected):
    for name, hexdigest in expected.items():
        path = directory / name
        common.require(path)
        if common.digest(path) != hexdigest:
            raise ValueError(f'SHA-256 mismatch: {path}')


def folder_id(files):
    return 'nano-' + sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()[:20]


def require_agreement(floor):
    # Compare both raw angles (discontinuous at pi) and their complex bins.
    minima = {'durations': 300, 'source': 50, 'spectrum': 10, 'cartesian': 50,
              'gen0': 60, 'gen1': 60, 'waveform': 40}
    for key in (*common.STAGES, 'cartesian'):
        value = floor[key]
        if not np.isfinite(value) or value < minima.get(key, 90):
            raise ValueError(f'ONNX vs converted Torch: {key}: {value:.3f} dB')


def floor_db(data):
    return {k[6:]: x.item() for k, x in data.items() if k.startswith('floor.')}


def compare(actual, expected):
    if actual.keys() != expected.keys():
        raise ValueError(f'Trace keys differ: {actual.keys() ^ expected.keys()}')
    for key, x in actual.items():
        np.testing.assert_array_equal(x, expected[key], err_msg=key, strict=True)


def check():
    root, lock = common.preflight()
    hashes(common.LAB, lock['inputs'])
    hashes(root, lock['files'])
    if (folder_id(lock['files']) != root.name or
            set(lock['files']) != {p.name for p in root.iterdir()}):
        raise ValueError(f'Fixture directory does not match the lock: {root}')
    print(f"Verified {len(lock['files'])} fixtures and {len(lock['inputs'])} inputs in {common.LAB}")
    from stages import Engines
    index = 5  # different lengths for the two sets of weights
    data = Engines(root).sentence(index, common.sentences()[index])
    require_agreement(floor_db(data))
    compare(data, load_file(root / common.filename(index)))
    print(f'{common.filename(index)}: ONNX, PyTorch and converted-weight floors reproduced exactly')


if __name__ == '__main__':
    check()

# SPDX-License-Identifier: Apache-2.0
"""Generate and atomically publish one complete, content-addressed fixture set."""
import json
import tempfile
from pathlib import Path

import common
import verify


def generate(root):
    import onnx
    from safetensors.numpy import load_file, save_file
    import graph
    import letters
    import stages
    import weights

    model = onnx.load(common.GRAPH)
    converted = weights.convert(model.graph, load_file(common.PRODUCT))
    save_file(converted, root / 'onnx-weights.safetensors')
    onnx.save(graph.expose(model), root / 'stages.onnx')
    save_file(letters.outputs(), root / 'bart.safetensors')
    engines = stages.Engines(root)
    for index, row in enumerate(common.sentences()):
        data = engines.sentence(index, row)
        floor = verify.floor_db(data)
        verify.require_agreement(floor)
        print(common.filename(index), ' '.join(f'{k}={v:.2f}' for k, v in floor.items()), flush=True)
        save_file(data, root / common.filename(index))


def publish():
    common.preflight(build=True)
    inputs = common.inputs()
    with tempfile.TemporaryDirectory(dir=common.work()) as tmp:
        root = Path(tmp) / 'payload'
        root.mkdir()
        generate(root)
        size = sum(p.stat().st_size for p in root.iterdir())
        if size > 1_000_000_000:
            raise ValueError(f'Fixture budget exceeded: {size} bytes')
        files = {p.name: common.digest(p) for p in root.iterdir()}
        target = common.LAB / 'fixtures' / verify.folder_id(files)
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            verify.hashes(target, files)
            if set(files) != {p.name for p in target.iterdir()}:
                raise ValueError(f'Unexpected files in {target}')
        else:
            root.rename(target)
        lock = dict(id=target.name, files=files, inputs=inputs)
        with tempfile.NamedTemporaryFile('w', dir=common.LOCK.parent, delete=False) as f:
            f.write(json.dumps(lock, sort_keys=True, indent=2) + '\n')
        Path(f.name).replace(common.LOCK)
        print(f'{target}: {size} bytes')


if __name__ == '__main__':
    publish()

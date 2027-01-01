# SPDX-License-Identifier: Apache-2.0
"""Independent numpy answers and deliberately invalid inputs, in a test tempdir."""
import json
from pathlib import Path
import struct
import sys
import zipfile

import numpy as np
from safetensors.numpy import load_file


def pack(header, size):
    raw = json.dumps(header).encode()
    raw += b" " * (-len(raw) % 8)
    return struct.pack("<Q", len(raw)) + raw + bytes(size)


def desc(offsets, shape=(2,), dtype="F32"):
    return dict(dtype=dtype, shape=shape, data_offsets=offsets)


def tensors(model, tmp):
    values = load_file(model / "kitten_tts_2_nano_en.safetensors")
    assert len(values) == 568
    assert values["bert.embeddings.position_embeddings.weight"].shape == (512, 128)
    manifest = []
    with (tmp / "numpy").open("wb") as out:
        for key, x in values.items():
            assert x.dtype == np.dtype("<f4")
            manifest.append(dict(key=key, shape=x.shape, size=x.size))
            out.write(x.tobytes())
    (tmp / "manifest").write_text(json.dumps(manifest))
    good = desc([0, 8])
    cases = {
        "tiny": b"\x01" * 7,
        "short": pack({"x": good}, 8)[:20],
        "length": b"\xff" * 8 + b"{}",
        "invalid-json": struct.pack("<Q", 8) + b"{broken}",
        "beyond": pack({"x": desc([0, 12], [3])}, 8),
        "reversed": pack({"x": desc([8, 0])}, 8),
        "overlap": pack({"a": good, "b": desc([4, 12])}, 16),
        "double": pack({"a": good, "b": good}, 8),
        "shape": pack({"x": desc([0, 8], (1, 3))}, 8),
        "overflow": pack({"x": desc([0, 8], (2**63, 2))}, 8),
        "short-offsets": pack({"x": desc([0])}, 8),
        "dtype": pack({"x": desc([0, 8], dtype="I32")}, 8),
        "trailing": pack({"x": good}, 12),
        "zero-dimension": pack({"x": desc([0, 8], [0])}, 8),
        "partial-floats": pack({"a": desc([0, 6], [1]), "b": desc([6, 12], [1])}, 12),
        "short-shape": pack({"x": desc([0, 8], [1])}, 8),
        "unaligned": pack({"x": desc([1, 9])}, 9),
        "nonfinite": pack({"x": good}, 8)[:-4] + struct.pack("<f", float("nan")),
        "negative": pack({"x": desc([-4, 4])}, 8),
        "duplicate": pack({"a": good, "b": desc([8, 16])}, 16).replace(b'"b"', b'"a"'),
        "gap": pack({"a": good, "b": desc([12, 20])}, 20),
    }
    (tmp / "bad").mkdir()
    for name, contents in cases.items():
        (tmp / "bad" / name).write_bytes(contents)
    (tmp / "unordered").write_bytes(pack({"z": desc([8, 16]), "a": good}, 16))


def styles(model, tmp):
    path = model / "voices_en.npz"
    with np.load(path) as arrays, (tmp / "numpy").open("wb") as out:
        assert len(arrays.files) == 10
        (tmp / "names").write_text("\n".join(arrays.files))
        for name in arrays.files:
            x = arrays[name]
            assert x.shape == (510, 256) and x.dtype == np.dtype("<f4")
            out.write(x.tobytes())
    with zipfile.ZipFile(path) as src:
        for defect in ("compression", "dtype", "shape"):
            with zipfile.ZipFile(tmp / defect, "w") as dst:
                for i, name in enumerate(src.namelist()):
                    data, method = src.read(name), zipfile.ZIP_STORED
                    if i == 3:
                        if defect == "compression":
                            method = zipfile.ZIP_DEFLATED
                        elif defect == "dtype":
                            data = data.replace(b"<f4", b"<i4", 1)
                        else:
                            data = data.replace(b"510, 256", b"256, 510", 1)
                    dst.writestr(name, data, method)
    # Mark an otherwise intact archive as compressed in just one header.
    raw = bytearray(path.read_bytes())
    directory = struct.unpack_from("<I", raw, len(raw) - 6)[0]
    for name, pos in [("local-method", 8), ("central-method", directory + 10)]:
        marked = raw.copy()
        marked[pos] = 8
        (tmp / name).write_bytes(marked)
    (tmp / "truncated").write_bytes(raw[:-12])
    raw[500] ^= 1
    (tmp / "crc").write_bytes(raw)


if __name__ == "__main__":
    {"tensors": tensors, "styles": styles}[sys.argv[1]](Path(sys.argv[2]), Path(sys.argv[3]))

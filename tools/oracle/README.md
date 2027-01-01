# English Nano comparison data

This is an offline test tool, not a product dependency. Run from the
checkout root. `LAB=${BLOOD_TTS_LAB:-$HOME/Projects/blood-tts-lab}`
needs `py/venv` (Python 3.12 with numpy, onnx, onnxruntime, safetensors,
torch, transformers and KittenML), `sources/KittenTTS` at `7dbd28f8d518`,
`sources/kitten-hf/kitten_tts_2_nano_en.onnx` and the seven pinned files in
`model/kitten`. The lock also records input fingerprints. Use the same
CPU runtime versions as LAB (`py/freeze.txt`) for byte-identical replay.

```
sh checks/oracle.sh lint
sh checks/oracle.sh tests
sh checks/oracle.sh check
```

These read the locked set; they never publish or update it. The check
hashes every input and fixture, then runs s05 through all three paths and
compares every tensor, including the measured floors. Only to **build**
a set (updates `tests/fixtures.lock`):

```
LAB=${BLOOD_TTS_LAB:-$HOME/Projects/blood-tts-lab}
"$LAB/py/venv/bin/python" tools/oracle/make.py
```

A complete payload under `LAB/work/oracle` is renamed into
`LAB/fixtures/<id>` before atomically replacing the lock. The ID is
`nano-` plus the first 20 hex characters of SHA-256 over Python's
`json.dumps(files, sort_keys=True)`; `files` maps every basename to its
full SHA-256. An existing set must match; it is never overwritten.

## Layout

Every safetensors value is float32, row-major, **time first**, including
integer-valued IDs, counts and bytes (exact at these sizes). No batch
axis. `sentences.json` supplies text, pinned KittenML phonemes, voice and
speed; zero-based row `i` maps to `s%02d.safetensors`.

* `ids [T]`, `speed [1]`, `style [256]`, `phases [9]`, `noise [max(N),9]`.
  The two models can predict different durations: use the **first N**
  noise rows for each. Standard normals from NumPy default_rng(12001+i),
  float32. Phases are zero for parity. No trimming, fades or clipping.
* `onnx.<stage>` = ONNX Runtime with the graph's embedded distilled
  weights. `torch.<stage>` = KittenML TorchModel with the **product**
  checkpoint. Each path uses **its own** T, D, H, M and N as defined
  in `docs/MODEL.md`. A stage is one of:

| key | dimensions | minimum paired dB over 13 cases |
|---|---|---:|
| `albert` | T × 768 | 105.19 |
| `text` | T × 256 | 129.20 |
| `prosody` | T × 384 | 111.11 |
| `unrounded` | T | 122.26 |
| `durations` | T | exact |
| `f0` | H | 114.08 |
| `energy` | H | 125.03 |
| `coarse` | H × 192 | 107.41 |
| `source` | N | 58.36 |
| `spectrum` | M × 22 (magnitude then phase) | 13.75 |
| `gen0` | 10H × 96 | 65.44 |
| `gen1` | M × 48 | 68.77 |
| `waveform` | N | 47.25 |

* `floor.<stage> [1]` is the signal-to-error ratio of **ONNX vs Torch
  loaded with the converted ONNX weights**, not vs `torch.<stage>`.
  `10 log10(sum(onnx²) / sum((onnx−converted)²))`; exact = 300 dB.
  These are end-to-end floors, not isolated layers. Small F0 errors
  integrate into phase drift. `floor.cartesian` additionally compares
  the spectrum in real/imaginary coordinates, avoiding ±π jumps on
  weak bins (minimum 59.90 dB). All mapped durations agreed exactly.
* `bart.safetensors`: key = case-sensitive word; value = UTF-8 bytes
  of the direct KittenML BART fallback pronunciation, one byte per f32,
  no terminator. For example `bytes(x.astype('uint8')).decode()`.
* `onnx-weights.safetensors`: 568 product names and shapes. For each
  `DequantizeLinear` broadcast `(float(q)−zero)*scale` on the declared
  axis. Transpose MatMul weights, split bidirectional LSTMs and reorder
  IOFC→IFCO for both matrices and both biases. Recover decoder affine
  constants from Mul/Add pairs. For folded weight norm store the kernel
  as v and its row norm as g. Only the unused `bert.pooler` pair is
  absent from the export; its two slots are zero placeholders.
* `stages.onnx`: same ONNX graph with `noise [1,N,9]` instead of its
  random node and named stage outputs. Feed input_ids int64 [1,T],
  style float32 [1,256], speed float32 [1], noise float32. Taps retain
  native axes (see `graph.py`); `stages.py` transposes them for storage.
  Use CPU with ORT graph optimizations **disabled**. On this Mac the
  optimized first ALBERT projection gave 48 dB instead of 133 dB and
  changed rounded durations. The unfused graph preserves f32 arithmetic.

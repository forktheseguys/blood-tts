# SPDX-License-Identifier: Apache-2.0
"""Read the published fixtures, not a reconstruction of them."""
import io
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

import numpy as np
import onnx
from safetensors.numpy import load_file

import common
import graph
import letters
import make
import verify
import weights


class Oracle(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root, cls.lock = common.preflight()

    def test_weights(self):
        mapped = load_file(self.root / 'onnx-weights.safetensors')
        product = load_file(common.PRODUCT)
        self.assertEqual(len(mapped), 568)
        self.assertEqual(mapped.keys(), product.keys())
        fresh = weights.convert(onnx.load(common.GRAPH).graph, product)
        for key, x in mapped.items():
            self.assertEqual(x.shape, product[key].shape, key)
            self.assertEqual(x.dtype, np.float32, key)
            np.testing.assert_array_equal(x, fresh[key], err_msg=key)
        self.assertFalse(np.array_equal(mapped['bert_encoder.weight'], product['bert_encoder.weight']))

    def test_graph(self):
        model = onnx.load(self.root / 'stages.onnx')
        onnx.checker.check_model(model)
        g = model.graph
        self.assertEqual({x.name for x in g.input}, {'input_ids', 'style', 'speed', 'noise'})
        self.assertFalse(any(n.op_type.startswith('Random') for n in g.node))
        self.assertEqual({x.name for x in g.output}, set(common.STAGES))
        self.assertTrue(model == graph.expose(onnx.load(common.GRAPH)), 'Graph taps differ')

    def test_sentences(self):
        rows = common.sentences()
        self.assertGreaterEqual(len({row['text'] for row in rows}), 12)
        self.assertGreaterEqual(len({row['voice'] for row in rows}), 4)
        self.assertEqual({row['speed'] for row in rows}, {0.8, 1, 1.3})
        lengths = [len(row['phonemes']) for row in rows]
        self.assertEqual((min(lengths), max(lengths)), (5, 350))
        with np.load(common.MODEL / 'voices_en.npz') as voices:
            for i, row in enumerate(rows):
                name = common.filename(i)
                data = load_file(self.root / name)
                with self.subTest(name=name):
                    ids = common.tokens(row['phonemes'])
                    t = len(ids)
                    self.assertEqual(t, len(row['phonemes']) + 3)
                    np.testing.assert_array_equal(data['ids'], ids)
                    np.testing.assert_array_equal(data['style'], voices[row['voice']][min(t-1, 509)])
                    np.testing.assert_array_equal(data['speed'], np.float32([row['speed']]))
                    np.testing.assert_array_equal(data['phases'], np.zeros(9))
                    lengths_out = []
                    for engine in ('onnx', 'torch'):
                        get = lambda k: data[engine + '.' + k]
                        d = get('durations')
                        np.testing.assert_array_equal(d, np.maximum(1, np.rint(get('unrounded'))))
                        h = int(d.sum()) * 2
                        lengths_out.append(h * 300)
                        shapes = {'albert': (t, 768), 'text': (t, 256), 'prosody': (t, 384),
                                  'durations': (t,), 'unrounded': (t,), 'f0': (h,), 'energy': (h,),
                                  'coarse': (h, 192), 'source': (h*300,), 'spectrum': (h*60+1, 22),
                                  'gen0': (h*10, 96), 'gen1': (h*60+1, 48), 'waveform': (h*300,)}
                        for k, shape in shapes.items():
                            self.assertEqual(get(k).shape, shape, k)
                            self.assertTrue(np.isfinite(get(k)).all(), k)
                            self.assertGreater(np.max(np.abs(get(k))), 0, k)
                    self.assertEqual(data['noise'].shape, (max(lengths_out), 9))
                    self.assertAlmostEqual(float(data['noise'].std()), 1, delta=0.02)
                    verify.require_agreement(verify.floor_db(data))

    def test_bart(self):
        saved = load_file(self.root / 'bart.safetensors')
        self.assertGreaterEqual(len(saved), 30)
        result = letters.outputs()
        self.assertEqual(result.keys(), saved.keys())
        for word, codes in saved.items():
            self.assertTrue(len(codes), word)
            np.testing.assert_array_equal(result[word], codes, err_msg=word)

    def test_file_set(self):
        names = {common.filename(i) for i in range(len(common.sentences()))}
        names.update(('bart.safetensors', 'onnx-weights.safetensors', 'stages.onnx'))
        self.assertEqual(names, set(self.lock['files']))
        self.assertEqual(names, {p.name for p in self.root.iterdir()})
        self.assertLessEqual(sum(p.stat().st_size for p in self.root.iterdir()), 1_000_000_000)

    def test_byte_flip_and_missing(self):
        name = 'bart.safetensors'
        with tempfile.TemporaryDirectory(dir=common.work()) as tmp:
            path = Path(tmp) / name
            path.write_bytes((self.root / name).read_bytes())
            expected = {name: self.lock['files'][name]}
            verify.hashes(path.parent, expected)
            with path.open('r+b') as f:
                x = f.read(1)[0]
                f.seek(0)
                f.write(bytes([x ^ 1]))
            with self.assertRaisesRegex(ValueError, name):
                verify.hashes(path.parent, expected)
            # Exercise the entry point too: a valid helper alone is not enough.
            with patch.object(common, 'preflight', return_value=(path.parent, {'inputs': {}, 'files': expected})):
                with self.assertRaisesRegex(ValueError, 'SHA-256 mismatch.*' + name):
                    verify.check()
            path.unlink()
            error = io.StringIO()
            with redirect_stderr(error), self.assertRaises(SystemExit) as missing:
                common.require(path)
            self.assertEqual(missing.exception.code, 2)
            self.assertIn(str(path), error.getvalue())

    def test_interrupted_publication(self):
        with tempfile.TemporaryDirectory(dir=common.work()) as tmp:
            lab = Path(tmp)
            lock = lab / 'fixtures.lock'
            lock.write_text('previous lock')

            def interrupted(root):
                (root / 's00.safetensors').write_bytes(b'incomplete')
                self.assertFalse((lab / 'fixtures').exists())
                raise InterruptedError()

            with patch.multiple(common, LAB=lab, LOCK=lock, INPUTS=(lock,)), \
                    patch.object(make, 'generate', interrupted), self.assertRaises(InterruptedError):
                make.publish()
            self.assertEqual(lock.read_text(), 'previous lock')
            self.assertFalse((lab / 'fixtures').exists())
            self.assertFalse(list((lab / 'work/oracle').iterdir()))

    def test_replay_difference(self):
        with self.assertRaises(AssertionError):
            verify.compare({'onnx.waveform': np.ones(8)}, {'onnx.waveform': np.zeros(8)})


if __name__ == '__main__':
    unittest.main(verbosity=2)

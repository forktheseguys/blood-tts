# SPDX-License-Identifier: Apache-2.0
"""Trace the unmodified KittenML forward pass with controlled random draws."""
import json
from contextlib import ExitStack
from unittest.mock import patch

import common  # configure offline lookup before importing KittenML
import numpy as np
import onnxruntime as ort
import torch
from kittenml.kittentts2_tiny.torch_model import TorchModel


def session(path):
    options = ort.SessionOptions()
    # Preserve the exported f32 MatMul. ORT's optimized path on this Mac
    # loses ~85 dB at the very first projection and changes rounded durations.
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), options, providers=['CPUExecutionProvider'])


def model(path):
    cfg = json.loads((common.MODEL / 'config.json').read_text())
    return TorchModel(cfg['models'][common.NAME]['architecture'], str(path), device='cpu', threads=1)


def time_first(outputs):
    result = {}
    for key, x in outputs.items():
        if key in ('text', 'coarse', 'spectrum', 'gen0', 'gen1'):
            x = x[0].T
        elif key in ('albert', 'prosody'):
            x = x[0]
        else:
            x = x.reshape(-1)
        result[key] = np.ascontiguousarray(x, dtype=np.float32)
    return result


def run_onnx(runtime, ids, style, speed, noise):
    feed = {'input_ids': np.int64([ids]), 'style': style[None], 'speed': np.float32([speed]),
            'noise': noise[None]}
    return time_first(dict(zip(common.STAGES, runtime.run(list(common.STAGES), feed))))


@torch.no_grad()
def run_torch(runtime, ids, style, speed, seed, phases):
    net = runtime.net
    p = net.predictor
    g = net.decoder.generator
    trace = {}

    def normals(x):
        # The second draw (one channel) is returned but never consumed by Generator.
        if x.shape[-1] == 1:
            return torch.zeros_like(x)
        assert x.shape == (1, x.shape[1], 9)
        trace['noise'] = torch.from_numpy(np.random.default_rng(seed).standard_normal(
            tuple(x.shape), dtype=np.float32))
        return trace['noise']

    with ExitStack() as stack:
        def tap(layer, key, select=lambda args, out: out):
            def capture(module, args, out):
                trace[key] = select(args, out)
            stack.callback(layer.register_forward_hook(capture).remove)

        tap(net.bert, 'albert')
        tap(net.text_encoder, 'text')
        tap(p.text_encoder, 'prosody')
        tap(p.duration_proj, 'unrounded', lambda a, y: y.sigmoid().sum(-1) / speed)
        tap(p.F0_proj, 'f0')
        tap(p.N_proj, 'energy')
        tap(g, 'coarse', lambda a, y: a[0])
        tap(g.m_source, 'source', lambda a, y: y[0])
        tap(g.noise_convs[0], 'spectrum', lambda a, y: a[0])
        # Generator adds the second branch into the first in-place. Snapshot both.
        for i, block in enumerate(g.resblocks):
            tap(block, i, lambda a, y: y.clone())
        stack.enter_context(patch.object(torch, 'randn_like', normals))
        stack.enter_context(patch.object(torch, 'rand', return_value=torch.from_numpy(phases[None].copy())))
        waveform, durations = runtime(ids, style, speed)

    for i in range(2):
        trace[f'gen{i}'] = (trace.pop(2*i) + trace.pop(2*i+1)) / 2
    noise = trace.pop('noise')[0].numpy()
    result = {k: v.numpy() for k, v in trace.items()}
    return time_first(dict(result, waveform=waveform, durations=durations)), noise


def db(reference, value):
    if reference.shape != value.shape:
        raise ValueError(f'Shape mismatch: {reference.shape} vs {value.shape}')
    error = np.sum(np.square(reference - value, dtype=np.float64))
    if error == 0:
        return 300.0
    return 10 * np.log10(np.sum(np.square(reference, dtype=np.float64)) / error)


def cartesian(spectrum):
    mag, phase = np.split(spectrum, 2, axis=1)
    return np.concatenate([mag * np.cos(phase), mag * np.sin(phase)], axis=1)


class Engines:
    def __init__(self, root):
        self.ort = session(root / 'stages.onnx')
        self.converted = model(root / 'onnx-weights.safetensors')
        self.product = model(common.PRODUCT)

    def sentence(self, index, row):
        ids = common.tokens(row['phonemes'])
        speed = row['speed']
        with np.load(common.MODEL / 'voices_en.npz') as voices:
            style = voices[row['voice']][min(len(ids) - 1, 509)]
        seed = 12001 + index
        phases = np.zeros(9, np.float32)
        mapped, z = run_torch(self.converted, ids, style, speed, seed, phases)
        original = run_onnx(self.ort, ids, style, speed, z)
        np.testing.assert_array_equal(mapped['durations'], original['durations'])
        product, z2 = run_torch(self.product, ids, style, speed, seed, phases)
        # Distilled and product weights can predict different utterance lengths.
        n = min(len(z), len(z2))
        np.testing.assert_array_equal(z[:n], z2[:n])
        data = dict(ids=np.float32(ids), style=style, speed=np.float32([speed]),
                    phases=phases, noise=max((z, z2), key=len))
        for key in common.STAGES:
            data['onnx.' + key] = original[key]
            data['torch.' + key] = product[key]
            data['floor.' + key] = np.float32([db(original[key], mapped[key])])
        data['floor.cartesian'] = np.float32([db(cartesian(original['spectrum']),
                                                 cartesian(mapped['spectrum']))])
        return data

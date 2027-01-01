# SPDX-License-Identifier: Apache-2.0
"""Restore the PyTorch state-dict layout from the pinned KittenML export."""
import numpy as np
from onnx import numpy_helper

LSTMS = ('text_encoder.lstm', 'predictor.text_encoder.lstms.0', 'predictor.text_encoder.lstms.2',
         'predictor.text_encoder.lstms.4', 'predictor.lstm', 'predictor.shared')


def gates(matrix):
    # ONNX packs input, output, forget, cell. Torch wants input, forget, cell, output.
    i, o, f, c = np.split(matrix, 4)
    return np.concatenate((i, f, c, o))


def convert(graph, product):
    values = {x.name: numpy_helper.to_array(x) for x in graph.initializer}
    for node in graph.node:
        if node.op_type == 'DequantizeLinear':
            q, scale, zero = (values[name] for name in node.input)
            shape = [1] * q.ndim
            shape[next(a.i for a in node.attribute if a.name == 'axis')] = -1
            values[node.output[0]] = (q.astype(np.float32) - zero.reshape(shape)) * scale.reshape(shape)

    state = {}
    for name, value in values.items():
        if not name.startswith('m.') or value.dtype != np.float32 or name.endswith('_scale'):
            continue
        key = name[2:].removesuffix('_dq')
        if key + '_v' in product:
            # The export folds weight norm. Choose v = effective kernel, g = ||v||.
            # For a silent row give v a nonzero direction but retain g = 0.
            v = value.copy()
            g = np.linalg.norm(v, axis=(1, 2), keepdims=True)
            v[g[:, 0, 0] == 0, 0, 0] = 1
            state[key + '_v'], state[key + '_g'] = v, g
        else:
            state[key] = value

    recurrent = (n for n in graph.node if n.op_type == 'LSTM')
    for prefix, node in zip(LSTMS, recurrent, strict=True):
        w, r, b = (values[name] for name in node.input[1:4])
        for d, suffix in enumerate(('', '_reverse')):
            for k, x in zip(('weight_ih', 'weight_hh', 'bias_ih', 'bias_hh'),
                            (w[d], r[d], *np.split(b[d], 2))):
                state[f'{prefix}.{k}_l0{suffix}'] = gates(x)

    # Anonymous MatMul initializers have a named bias on the following Add.
    # A decoder AdaIN's named style Gemm precedes its two anonymous affine constants.
    for i, n in enumerate(graph.node):
        if n.op_type == 'MatMul' and n.input[1] in values:
            add = graph.node[i + 1]
            assert add.op_type == 'Add' and add.input[1] == n.output[0]
            key = add.input[0].removeprefix('m.').removesuffix('bias') + 'weight'
            state[key] = values[n.input[1]].T
        elif n.op_type == 'Gemm' and n.input[2].startswith('m.decoder.'):
            norm = n.input[2][2:].removesuffix('fc.bias') + 'norm.'
        elif n.op_type == 'Mul' and n.input[1].startswith('onnx::Mul_'):
            add = graph.node[i + 1]
            assert add.op_type == 'Add' and add.input[0] == n.output[0]
            state[norm + 'weight'] = values[n.input[1]].reshape(-1)
            state[norm + 'bias'] = values[add.input[1]].reshape(-1)

    # No pooler was exported: the network consumes the sequence, not a pooled token.
    for k in ('bert.pooler.weight', 'bert.pooler.bias'):
        state[k] = np.zeros_like(product[k])
    if state.keys() != product.keys():
        raise ValueError(f'State dict mismatch: {state.keys() ^ product.keys()}')
    for k, x in state.items():
        if x.shape != product[k].shape or x.dtype != np.float32:
            raise ValueError(f'{k}: unexpected {x.shape} {x.dtype}')
    return {k: np.ascontiguousarray(v) for k, v in state.items()}

# SPDX-License-Identifier: Apache-2.0
"""Pin taps by value name in the English Nano opset-17 export."""
import onnx
from onnx import TensorProto, helper

# Original values and their native shapes. Keep Identity outputs separate from
# internal values so as not to rename edges or disturb the numerical graph.
TAPS = {
    'albert': ('/bert/encoder/albert_layer_groups.0/albert_layers.0/'
               'full_layer_layer_norm_11/LayerNormalization_output_0', [1, 'tokens', 768]),
    'text': ('/Transpose_2_output_0', [1, 256, 'tokens']),
    'prosody': ('/Concat_4_output_0', [1, 'tokens', 384]),
    'unrounded': ('/Gather_4_output_0', ['tokens']),
    'f0': ('/Gather_19_output_0', [1, 'coarse_frames']),
    'energy': ('/Gather_20_output_0', [1, 'coarse_frames']),
    'coarse': ('/Mul_96_output_0', [1, 192, 'coarse_frames']),
    'source': ('/Gather_36_output_0', [1, 'samples']),
    'spectrum': ('/Concat_11_output_0', [1, 22, 'bins_time']),
    'gen0': ('/Div_85_output_0', [1, 96, 'level0_frames']),
    'gen1': ('/Div_121_output_0', [1, 48, 'bins_time']),
}


def expose(model):
    g = model.graph
    random, = (n for n in g.node if n.op_type == 'RandomNormalLike')
    g.input.append(helper.make_tensor_value_info('noise', TensorProto.FLOAT, [1, 'samples', 9]))
    random.CopyFrom(helper.make_node('Identity', ['noise'], list(random.output)))
    for name, (value, shape) in TAPS.items():
        g.node.append(helper.make_node('Identity', [value], [name]))
        g.output.append(helper.make_tensor_value_info(name, TensorProto.FLOAT, shape))
    onnx.checker.check_model(model)
    return model

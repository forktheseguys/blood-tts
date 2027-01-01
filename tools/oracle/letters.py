# SPDX-License-Identifier: Apache-2.0
"""Exercise KittenML's greedy BART directly, including dictionary words."""
import numpy as np

from common import MODEL

WORDS = '''apple water jacket butter river moon feather twelve Tuesday first
           Julia evergreen walking science guitar thistle softly winner breeze wax
           kitten parchment through rhythm thought xylophone Zephyr arbor lunar
           wavelength sidewalk starfish doesn't telescope marigold
           supercalifragilisticexpialidocious'''.split()


def outputs():
    import torch
    from kittenml.kittentts2_tiny.frontend.english import Fallback
    torch.set_num_threads(1)
    root = MODEL / 'g2p'
    model = Fallback(str(root / 'g2p_bart_en_us'), str(root / 'cmu_misaki_us.json'))
    return {word: np.array(list(model._bart(word).encode()), dtype=np.float32) for word in WORDS}

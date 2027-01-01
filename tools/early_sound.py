# SPDX-License-Identifier: Apache-2.0
"""Recompute the joined-window experiment on KittenML's float32 model, offline."""
import argparse
import json
import math
import os
from pathlib import Path
from statistics import median
import sys

from measure import TEXTS, local_environment

LAB = Path(os.environ.get('BLOOD_TTS_LAB', Path.home() / 'Projects/blood-tts-lab'))
DOCS = Path(__file__).resolve().parents[1] / 'docs'
VOICES = ('eleanor', 'iris', 'martha', 'max', 'otis')
SIZES = ((64, 8), (64, 12), (96, 12), (128, 12))
SEED = 2718


def windows(total, first, probes):
    """Coarse-frame indices: prefix, then evenly spaced 16-frame excerpts."""
    if total < first + 16:
        raise ValueError(f'only {total} frames for prefix {first}')
    indices = list(range(first))
    for i in range(probes):
        start = first + round(i * (total - first - 16) / (probes - 1))
        indices.extend(range(start, start + 16))
    return indices


def mel_filters():
    import torch
    # 80 triangular filters, uniformly spaced on the mel scale from 0 to 12 kHz.
    edges = 700 * (torch.logspace(0, math.log10(1 + 12000/700), 82) - 1)
    hz = torch.linspace(0, 12000, 513)
    ramps = hz[None, :] - edges[:, None]
    slopes = ramps[:-1] / edges.diff()[:, None]
    falling = -ramps[2:] / edges.diff()[1:, None]
    return torch.minimum(slopes[:-1], falling).clamp_min(0)


def compare(full, joined, filters):
    import torch
    pair = torch.stack((full, joined))
    power = torch.stft(pair, 1024, 240, window=torch.hann_window(1024),
                       return_complex=True).abs().square()
    mel = filters @ power
    log = 10 * mel.clamp_min(mel[0].max() * 1e-8).log10()
    error = (log[1] - log[0]).abs().mean().item()
    level = 20 * math.log10((joined.norm() / full.norm()).item())
    return round(error, 4), round(level, 4)


def study():
    import torch
    from kittenml.kittentts2_tiny.model import KittenTTS2Tiny
    model = KittenTTS2Tiny(str(LAB / 'model/kitten'), backend='torch', device='cpu', threads=1)
    runtime = model._torch_model('en')
    generator = runtime.net.decoder.generator
    inputs = {}
    for case, text in TEXTS.items():
        phonemes, = model.phonemize(text, 'en')
        inputs[case] = model._tokens(phonemes)
    filters = mel_filters()
    rows = []
    with torch.no_grad():
        for voice in VOICES:
            for case, tokens in inputs.items():
                style = model._pack('en', voice)[min(509, len(tokens)-1)]
                # Record the full utterance just before the expensive generator.
                captured = []
                hook = generator.register_forward_pre_hook(lambda module, args: captured.append(args))
                try:
                    torch.manual_seed(SEED)
                    audio, durations = runtime(tokens, style)
                finally:
                    hook.remove()
                (features, speaker, pitch), = captured
                full = torch.from_numpy(audio)
                total = features.size(-1)
                if not total == pitch.size(-1) == 2 * sum(durations) == len(audio) // 300:
                    raise ValueError('unexpected generator frame rate')
                onset = int((full.abs() > full.abs().max()/100).nonzero()[0].item())
                for first, probes in SIZES:
                    idx = windows(total, first, probes)
                    torch.manual_seed(SEED)
                    joined = generator(features[..., idx], speaker, pitch[..., idx]).flatten()
                    # Do not score the probe splice as speech. Keep four frames
                    # (50 ms) in reserve there for the eventual fade/guard.
                    end = 300 * (first - 4)
                    distance, level = compare(full[onset:end], joined[onset:end], filters)
                    rows.append(dict(voice=voice, case=case, frames=total, onset=onset,
                                     first=first, probes=probes, mel_db=distance, level_db=level))
    return dict(seed=SEED, texts=TEXTS, tokens=inputs, rows=rows)


def table(data):
    lines = []
    for first, probes in SIZES:
        rows = [r for r in data['rows'] if (r['first'], r['probes']) == (first, probes)]
        errors = [r['mel_db'] for r in rows]
        levels = [r['level_db'] for r in rows]
        shortest = min((first - 4)*12.5 - r['onset']/24 for r in rows)
        lines.append(f'| {first} + {probes}×16 | {len(rows)} | {median(errors):.2f} | {max(errors):.2f} '
                     f'| {min(levels):+.2f} to {max(levels):+.2f} | {shortest:.0f} |')
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check', action='store_true', help='compare with saved study and table')
    mode.add_argument('-o', '--output', type=Path, help='save a new study')
    args = parser.parse_args()
    local_environment()
    os.environ.update(HF_HOME=str(LAB / 'caches/hf'), HF_HUB_OFFLINE='1')
    sys.path.insert(0, str(LAB / 'sources/KittenTTS'))
    try:
        data = study()
    except (ImportError, OSError) as exc:
        parser.error(f'LAB dependency: {exc}')
    report = table(data)
    print(report)
    if args.check:
        saved = json.loads((DOCS / 'early-sound.json').read_text())
        if data != saved or report not in (DOCS / 'WINDOWS.md').read_text():
            sys.exit('Joined windows differ from the saved study or table.')
    else:
        args.output.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()

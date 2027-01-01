# SPDX-License-Identifier: Apache-2.0
"""Check synthesized WAVs against the stored blood-tts recordings."""
from functools import cache
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import wave

from oracle.common import LAB, digest, require

ASR = (LAB / 'caches/hf/hub/models--KittenML--kitten-asr-tiny/snapshots'
       / '511b9ccf6144958e625cf8964b04501d196c9883')
CORPUS = Path('tests/audio.tsv')
RECORD = Path('tests/audio.json')


def preflight():
    for name in ('model.safetensors', 'config.json', 'preprocessor_config.json', 'generation_config.json',
                 'chat_template.jinja', 'merges.txt', 'vocab.json', 'tokenizer.json', 'tokenizer_config.json',
                 'special_tokens_map.json', 'added_tokens.json'):
        require(ASR / name)
    require(CORPUS)


def cases():
    pairs = [line.split('\t') for line in CORPUS.read_text().splitlines()]
    if len(pairs) != 30 or len({t for v, t in pairs}) != 30 or len({v for v, t in pairs}) != 4:
        raise ValueError('Expected 30 distinct texts across four voices')
    return [dict(voice=voice, text=text) for voice, text in pairs]


def words(text):
    from num2words import num2words
    text = re.sub(r'\d+', lambda m: num2words(int(m[0])), text.lower())
    return re.findall('[a-z]+', text.replace("'", '').replace('’', ''))


def edits(text, transcript):
    target = words(transcript)
    row = list(range(len(target) + 1))
    for i, word in enumerate(words(text), 1):
        prev, row = row, [i]
        for j, heard in enumerate(target, 1):
            row.append(min(row[-1] + 1, prev[j] + 1, prev[j - 1] + (word != heard)))
    return row[-1]


@cache
def recognizer():
    import torch
    from kittenml.kittenasr import KittenASR
    torch.set_num_threads(4)
    return KittenASR(str(ASR), device='cpu')


def transcribe(path):
    return recognizer().transcribe(str(path), language='English')


def measure(path, stored=None, recognize=transcribe):
    import numpy as np
    with wave.open(str(path)) as f:
        if (f.getnchannels(), f.getsampwidth(), f.getframerate()) != (1, 2, 24000):
            raise ValueError(f'{path}: expected mono 16-bit 24 kHz')
        count = f.getnframes()
        samples = np.frombuffer(f.readframes(count), '<i2').astype(float)
    if not count or len(samples) != count or not samples.any():
        raise ValueError(f'{path}: empty, truncated or silent')
    sha = digest(path)
    if stored and sha == stored['sha256']:
        transcript = stored['transcript']
    else:
        transcript = recognize(path)
    return dict(sha256=sha, seconds=count / 24000, rms=float(np.sqrt(np.mean(samples**2)) / 32768),
                clipped=float(np.mean(np.abs(samples) >= 32767)), transcript=transcript)


def speak(path, voice, text, model, *options):
    path.unlink(missing_ok=True)
    cmd = ['out/blood-tts', '--model', model, *options]
    subprocess.run([*cmd, '--voice', voice, '-o', path, text], check=True, stdout=subprocess.DEVNULL)


def validate(rows):
    if [(r['voice'], r['text']) for r in rows] != [(c['voice'], c['text']) for c in cases()]:
        raise ValueError('Recording must match all 30 cases in order')
    for i, row in enumerate(rows, 1):
        r = row['expected']
        if not (re.fullmatch('[a-f0-9]{64}', r['sha256']) and r['transcript'].strip()
                and 0 < r['seconds'] < math.inf and 0 < r['rms'] <= 1 and 0 <= r['clipped'] <= 1):
            raise ValueError(f'Bad measurement: case {i}')


def fixtures():
    require(RECORD)
    rows = json.loads(RECORD.read_text())
    validate(rows)
    return rows


def record(path, model):
    rows = cases()
    for i, row in enumerate(rows, 1):
        speak(path, row['voice'], row['text'], model)
        row['expected'] = measure(path)
        print(i, row['expected'], flush=True)
    validate(rows)
    RECORD.write_text(json.dumps(rows, indent=2, ensure_ascii=False) + '\n')


def problems(case, now):
    old = case['expected']
    faults = []
    # Reject new transcription errors even when the overall error rate is unchanged.
    if words(now['transcript']) not in (words(case['text']), words(old['transcript'])):
        faults.append('word')
    if abs(now['seconds'] - old['seconds']) > .05:
        faults.append('duration')
    if abs(20 * math.log10(now['rms'] / old['rms'])) > .2:
        faults.append('level')
    if now['clipped'] > old['clipped']:
        faults.append('clip')
    if now['sha256'] == old['sha256'] and now != old:
        faults.append('inconsistent stored metrics')
    return faults


def judge(rows, current):
    validate(rows)
    errors = []
    total = errors_heard = 0
    for case, now in zip(rows, current, strict=True):
        text = case['text']
        total += len(words(text))
        errors_heard += edits(text, now['transcript'])
        for fault in problems(case, now):
            errors.append(f'{fault} regression: {text} → {now["transcript"]}')
    print(f'WER: {errors_heard}/{total} ({100*errors_heard/total:.2f}%)')
    if errors:
        raise ValueError('\n'.join(errors))


def check(path, model):
    rows = fixtures()
    current = []
    for i, case in enumerate(rows, 1):
        speak(path, case['voice'], case['text'], model)
        now = measure(path, case['expected'])
        current.append(now)
        source = 'cached' if now['sha256'] == case['expected']['sha256'] else 'transcribed'
        print(f'WAV {i:02} {source}', now, flush=True)
    judge(rows, current)


if __name__ == '__main__':
    preflight()
    if sys.argv[1:] == ['preflight']:
        require(RECORD)
    elif len(sys.argv) == 3 and sys.argv[1] in ('record', 'check'):
        root = LAB / 'work/audio'
        root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root) as work:
            action = record if sys.argv[1] == 'record' else check
            action(Path(work) / 'speech.wav', sys.argv[2])
    else:
        sys.exit('Use preflight, record MODEL or check MODEL.')

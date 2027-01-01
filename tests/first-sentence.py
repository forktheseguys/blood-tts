# SPDX-License-Identifier: Apache-2.0
"""Exercise the installed model with the real executable, never an audio device."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import tempfile
import wave

import numpy as np


work = Path(sys.argv[1])
model = work / 'local model'
env = dict(os.environ, BLOOD_TTS_MODEL=str(model))
binary = Path('out/blood-tts').resolve()


def run(*args, stdin=b'', status=0, workers='8'):
    p = sp.run([binary, *args], input=stdin, env=dict(env, BLOOD_THREADS=workers), capture_output=True)
    assert p.returncode == status, (args, p.returncode, p.stderr)
    if status:
        assert not p.stdout and p.stderr.endswith(b'.\n') and p.stderr.count(b'\n') == 1, p
        return p.stderr
    assert not p.stderr, p.stderr
    return p.stdout


hello = 'Hello there.'
wav = work / 'speech.wav'
assert not run(hello, '-o', wav)
with wave.open(str(wav)) as f:
    assert (f.getframerate(), f.getnchannels(), f.getsampwidth()) == (24000, 1, 2)
    assert f.getcomptype() == 'NONE'
    pcm = f.readframes(f.getnframes())
    assert len(pcm) == 2 * f.getnframes() == wav.stat().st_size - 44
x = np.frombuffer(pcm, '<i2').astype(float)
# Eleanor's reference length and level: catch an untrimmed end token,
# changed gain or loss of the sign bit, without pinning every float.
assert len(x) == 22920 and 2850 < x.std() < 2970, (len(x), x.std())
assert x.min() < -10000 and x.max() > 10000
own = np.frombuffer(run('--own-level', hello), '<i2').astype(float)
assert len(own) == len(x) and 5100 < own.std() < 5300
assert own.min() < -10000 and own.max() > 10000
assert x[0] == x[-1] == 0
assert run('--threads', '1', stdin=hello.encode(), workers='1') == pcm
print('Hello there.: 24 kHz mono WAV, same bytes on stdin → raw')

target = work / 'target.wav'
target.write_bytes(b'old contents' * 5000)
link = work / 'link.wav'
link.symlink_to(target.name)
assert not run(hello, '-o', link)
assert link.is_symlink() and target.read_bytes() == wav.read_bytes()
assert not run(hello, '-o', os.devnull)
print('WAV output: existing link and null device')

# Two full blocks of lead-in before the first block over -34 dB RMS.
def first_block(samples):
    power = np.mean(samples.reshape(-1, 120) ** 2, axis=1)
    return np.flatnonzero(power > np.max(samples ** 2) * 10 ** (-34 / 10))[0]


assert first_block(x) == 2
assert run('-o', '-', '--threads', '4', hello, workers='4') == pcm
assert run('--voice', 'eLeAnor', '--speed', '1', '--threads', '8', hello) == pcm
assert run('--', hello) == pcm
assert run('--', '-5 degrees.') == run('minus five degrees.')
assert run('--model', model, hello) == pcm
slower = run(hello, '--speed', '.5')
faster = run('--speed', '2', hello)
assert len(faster) < len(pcm) < len(slower)
voices = run('--voices').decode().splitlines()
assert len(voices) == 10
# One fixed multiplier per key, including the preview, splice and suffix.
# The two conversions to signed PCM each cost at most half a count.
gains = dict(eleanor=.5599852, martha=.7475228, serena=.4887746, iris=1.2763393,
             grace=.6715591, edith=.7382136, otis=.8862177, vincent=.7100042,
             max=1.5801362, danny=1.0149724)
medium = json.loads(Path('tools/texts.json').read_text())['medium']
for row in voices:
    name = row.split('\t')[0]
    gain = gains[name.lower()]
    for text in (hello, medium):
        base = np.frombuffer(run('--voice', name, '--own-level', text), '<i2').astype(float)
        output = np.frombuffer(run('--voice', name, text), '<i2').astype(float)
        assert len(base) == len(output) and np.max(np.abs(output)) < 32767
        linear = (np.abs(base) < 32767) & (np.abs(base * gain) < 31128)
        assert linear.sum() > .99 * len(base)
        assert np.max(np.abs(output[linear] - base[linear] * gain)) <= .51 * (1 + gain), name
print('Fixed levels: 10 voices, short and streamed speech')
# At half speed Grace used to leave over half a second of noise and silence.
# Check the actual PCM on the same 5 ms grid as the full-wave comparisons.
for row in voices:
    voice = row.split('\t')[0]
    recipe = run('--voice', voice, '--speed', '0.5', 'The recipe needs 250 g of flour and 3 eggs.')
    samples = np.frombuffer(recipe, '<i2').astype(float)
    assert first_block(samples) == 2, (voice, first_block(samples))
print('Opening pause: 10 voices at half speed')

# Measure clear speech separately: a single soft block can precede a gap.
def check_onset(case):
    voice, speed, text = case
    raw = run('--voice', voice, '--speed', speed, '--threads', '4', text, workers='4')
    samples = np.frombuffer(raw, '<i2').astype(float)
    blocks = samples.reshape(-1, 120)
    clear = np.mean(blocks ** 2, axis=1) > np.max(samples ** 2) / 1000
    hits = np.flatnonzero(clear[:-1] & clear[1:])
    assert len(hits), (case, 'no sustained speech')
    return hits[0] * 5


openings = (hello, 'Zip it.', 'Hold on.', 'Four men fixed the fence.', 'She paid $5.99.')
with ThreadPoolExecutor(max_workers=3) as pool:
    for speed in ('0.5', '1'):
        cases = [(row.split('\t')[0], speed, text) for row in voices for text in openings]
        median = np.median(list(pool.map(check_onset, cases)))
        assert median <= 40, (speed, median)
        print(f'Clear speech: {len(voices)} voices × {len(openings)} sentences at {speed}, median {median} ms')
check_onset(('Max', '0.6', 'Four men fixed the fence.'))

name, description = voices[1].split('\t')
alternate = run('--voice', name, hello)
assert alternate != pcm and alternate == run(hello, '--voice', description)
help_text = run('--help')
for flag in (b'-o', b'--voice', b'--speed', b'--voices', b'--model', b'--threads', b'--version'):
    assert flag in help_text

# A very short sentence joins the next one, but not across paragraphs.
joined = run(hello + ' ' + hello)
separate = pcm + bytes(7200) + pcm
assert len(pcm) < len(joined) < len(separate)
paragraphs = hello + '\n\n' + hello
assert run(paragraphs) == separate
assert not run('-o', work / 'joined.wav', stdin=paragraphs.encode())
assert (work / 'joined.wav').read_bytes()[44:] == separate
longer = 'Here is a sentence long enough to stand on its own.'
assert run(longer + ' ' + hello) == run(longer) + bytes(7200) + pcm

for args in ([], [''], ['  '], ['...?!'], ['👋'], ['--not-an-option'], ['--voice'],
             ['--voice', 'Nobody', hello], ['-o'], ['--model'], ['--threads', '0', hello],
             ['--model', '--voice', hello], ['--threads', '-1', hello], ['--threads', '1.5', hello],
             ['--speed', 'inf', hello], ['--speed', 'nan', hello], ['--speed', '.49', hello],
             ['--speed', '2.1', hello]):
    run(*args, status=2)
run(stdin=b'\xff', status=2)
run(hello, '--model', work / 'missing', status=1)
run(hello, '-o', work / 'missing' / 'out.wav', status=1)
run('', '-o', wav, status=2)
assert wav.read_bytes()[44:] == pcm

# A valid name whose style is absent is a damaged model, not wrong usage.
with tempfile.TemporaryDirectory(dir=work) as folder:
    broken = Path(folder)
    for name in ('english.lex', 'voices_en.npz', 'vocab.json', 'g2p', 'kitten_tts_2_nano_en.safetensors'):
        (broken / name).symlink_to((model / name).resolve())
    config = json.loads((model / 'config.json').read_text())
    config['voices']['en'][0]['key'] = 'absent'
    (broken / 'config.json').write_text(json.dumps(config))
    run(hello, '--model', broken, status=1)

master, slave = os.openpty()
os.set_blocking(slave, False)  # A broken tty guard must fail, not fill a pty and hang.
try:
    p = sp.run([binary, hello], stdout=slave, stderr=sp.PIPE, env=env)
    assert p.returncode == 2 and b'-o' in p.stderr and p.stderr.count(b'\n') == 1, p
finally:
    os.close(slave)
    os.close(master)
read, write = os.pipe()
os.close(read)
try:
    p = sp.run([binary, hello], stdout=write, stderr=sp.PIPE, env=env)
    assert p.returncode == 0 and not p.stderr, p
finally:
    os.close(write)
print('D5/D8/D9: options, voices, rates, joins, pauses, errors, terminal and closed pipe')

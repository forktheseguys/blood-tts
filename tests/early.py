# SPDX-License-Identifier: Apache-2.0
"""Observe real generator calls and stdout deliveries in a disposable CLI build."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import subprocess as sp
import sys
import wave


def instrument(work):
    root = work / 'src'
    for folder in ('voice', 'app'):
        shutil.copytree(folder, root / folder)
    for name in ('workspace.blood', 'package.lock'):
        shutil.copy(name, root)

    def insert(path, marker, trace):
        path = root / path
        code = path.read_text()
        assert code.count(marker) == 1, marker
        path.write_text(code.replace(marker, marker + '\n' + trace))

    path = root / 'voice/session.blood'
    code = path.read_text().replace('priv flag: std.sync.Atomic<bool>', '''priv flag: std.sync.Atomic<bool>
        priv cut: std.sync.Atomic<u64>
        priv generated: std.sync.Atomic<u64>''').replace('Stop { flag:', '''Stop {
        cut: std.sync.Atomic.new(0u64), generated: std.sync.Atomic.new(0u64), flag:''')
    # Capture the exact decode before mixing, for the larger trim regression set.
    code = code.replace('priv wave: Vec<f32>', '''priv wave: Vec<f32>
        priv proof: std.bytes.Bytes''').replace('gap: 0,', 'proof: std.bytes.Bytes.new(), gap: 0,')
    path.write_text(code + '''
pub fn Stop.record(stop: Stop, count: u64) {
    let _ = stop.generated.fetch_add(count, .Relaxed)
}
pub fn Session.proof(s: Session) -> std.bytes.Bytes {
    s.state.with { mut t => std.mem.replace(mut t.proof, std.bytes.Bytes.new()) }
}
pub fn Session.cut(s: Session) -> u64 { s.stop.cut.load(.Relaxed) }
pub fn Session.generated(s: Session) -> u64 { s.stop.generated.load(.Relaxed) }
''')
    insert('voice/early.blood', 'let exact = finish_wave(move wave, rest.durations, t.speed, stop, voice_gain(m, t.key))?',
           '    append_pcm(mut t.proof, rest.overlap)\n    append_pcm(mut t.proof, exact)')
    insert('app/main.blood', 'if !spoke { return error(2, "Provide some text to speak.") }',
           '    std.sys.Stdio.write_out_no_sigpipe(session.proof().view_of())?')
    insert('voice/speech.blood', 'let start = std.num.max(onset, 240) - 240', '    stop.cut.store(start, .Relaxed)')
    insert('voice/net/generator.blood', 'let source = harmonic_source(hz, w.source, w.bias, move noise, stop, threads)?',
           '    stop.record(hz.len())')
    insert('app/main.blood', 'std.sys.Stdio.write_out_no_sigpipe(bytes.view_of())?',
           '            std.sys.Stdio.eprintln("${session.generated()} ${bytes.len()} ${std.perf.now_ns()} ${session.cut()}")')


if sys.argv[1] == 'instrument':
    instrument(Path(sys.argv[2]))
    sys.exit()

import calibrate
import torch
from early_sound import TEXTS, VOICES, compare, mel_filters
from statistics import median

work = Path(sys.argv[2])
torch.set_num_threads(1)
filters = mel_filters()
sentences = [
    TEXTS['medium'],
    'The children took turns reading the story aloud while their teacher drew a map of the island on the board.',
    'At the end of the concert the conductor stepped aside and asked the young musicians to take another bow.',
    'Six little boats crossed the harbor before the wind changed and carried the rain back over the city.',
    'If the library is still open when you get there, please ask about the book we ordered on Tuesday morning.',
    TEXTS['long'],
]


def samples(pcm):
    return torch.frombuffer(bytearray(pcm), dtype=torch.int16).float()


def verify(trace, label, wav=None, speed=1.0):
    events = [tuple(map(int, row.split())) for row in trace.stderr.splitlines()]
    assert all(0 < n <= 4800 and n % 2 == 0 for _, n, _, _ in events)
    size = sum(n for _, n, _, _ in events)
    pcm = trace.stdout[:size]
    held = samples(trace.stdout[size:size + 1440])
    exact = trace.stdout[size + 1440:]
    if wav is not None:
        assert exact == wav, label
    # Count the frames entering generate, not the contents of a delivery buffer.
    partial, _, start, opening_cut = events[0]
    total = events[-1][0] - partial
    assert 0 < partial < total and total >= 400, (label, partial, total)
    if speed == 1:
        first = 68 + total // 16
        probes = min(24, max(16, total // 40))
        width = min(16, max(5, total // 100))
        if total <= 560:
            assert partial <= 200, label
    else:
        first = 64 + total * 3 // 10 if speed < 1 else 80 + total // 5
        probes, width = min(24, max(12, total // 40)), 16
    assert partial == first + probes * width, (label, partial, total)
    split = next(i for i, row in enumerate(events) if row[0] != partial)
    assert all(count == partial + total for count, _, _, _ in events[split:])
    at = sum(n for _, n, _, _ in events[:split]) // 2
    file_cut = events[split][3]
    # Use the independently traced onset decisions, never a best-fit shift.
    delta = opening_cut - file_cut
    assert at + opening_cut == first * 300 - 1920, label
    assert len(pcm) + 2 * delta == len(exact), (label, opening_cut, file_cut, len(pcm), len(exact))
    end = at + 720
    assert pcm[(end-1)*2:] == exact[(end+delta-1)*2:] and len(pcm) > end*2, label
    x, y = samples(exact), samples(pcm)
    gain = torch.arange(720) / 719
    mix = held * (1 - gain) + x[at+delta:end+delta] * gain
    # Quantizing the two inputs separately costs at most one PCM unit.
    assert (mix.round() - y[at:end]).abs().max() <= 1, label
    lo = max(0, -delta)
    assert not torch.equal(x[lo+delta:at+delta], y[lo:at]), label
    mel, level = compare(x[lo+delta:end+delta], y[lo:end], filters)
    peak = 20 * torch.log10(y[:end].abs().max() / x.abs().max()).item()
    middle = at + delta + 360
    step = y[at-1:end+1].diff().abs().max().item()
    reference = x[middle-480:middle+481].diff().abs().max().item()
    # The entire 40 ms can be digital silence. Then only a zero step passes.
    jump = f'{step / reference:.3f}' if reference else f'{step:g}/0'
    onset = int((y.abs() > y.abs().max()/100).nonzero()[0].item())
    runway = (at - onset) / 24
    elapsed = (events[split][2] - start) / 1e6
    timing = '' if wav is None else f' speech {runway:.2f} remaining {elapsed:.2f} ms ratio {runway/elapsed:.2f}'
    print(f'{label} frames {partial}/{total} samples {at}/{len(y)} cuts {opening_cut}/{file_cut} '
          f'mel {mel:.4f} level {level:+.4f} peak {peak:+.3f} jump {jump}{timing}', flush=True)
    assert mel <= 2.5 and abs(level) <= 2 and peak <= 3 and step <= 1.5 * reference, label
    # Twice the measured 23 ms/s plus margin at normal speed. Keep the
    # 10x budget at other rates. Include the trim regressions in this gate.
    cost_ms = 31.25 if speed == 1 else 100
    assert runway >= 2 * cost_ms * total / 80, label
    return pcm, mel, delta, runway, elapsed, total


def render(args, env=None):
    return sp.run([work / 'trace', *args], check=True, capture_output=True, env=env)


def file_pcm(job):
    label, args = job
    path = work / (label.replace('/', '-') + '.wav')
    sp.run([work / 'blood-tts', '--threads', '1', '-o', path, *args], check=True, env=single)
    with wave.open(str(path)) as f:
        return f.readframes(f.getnframes())


def replay(row):
    voice, speed, _, _, text = row
    return render(['--threads', '1', '--voice', voice, '--speed', speed, text], single)


rows = [line.split('\t') for line in Path('tests/early.tsv').read_text().splitlines() if not line.startswith('#')]
# Keep exercising the full long opening, even though the default now divides it.
jobs = [(f'{v}/{i+1}', ['--voice', v, *(['--clauses', '1'] if text == TEXTS['long'] else []), text])
        for v in VOICES for i, text in enumerate(sentences)]
jobs.append(('350-phones', ['--voice', 'eleanor', 'go ' * 87 + 'a']))
# Parallelize independent single-worker decodes, not the timing trials.
single = dict(os.environ, BLOOD_THREADS='1')
with ThreadPoolExecutor(max_workers=8) as pool:
    deltas = []
    for i, (row, trace) in enumerate(zip(rows, pool.map(replay, rows), strict=True)):
        _, _, delta, *_ = verify(trace, f'trim/{i+1}/{row[0]}', speed=float(row[1]))
        deltas.append(delta)
    files = list(pool.map(file_pcm, jobs))
old = [d for d, r in zip(deltas, rows) if r[2] != '-']
new = [d for d, r in zip(deltas, rows) if r[2] == '-']
assert len(old) == 22 and min(old) < 0 < max(old)
assert len({r[4] for r in rows if r[2] == '-'}) >= 40 and any(new)
print(f'PASS O2 trim: {len(old)} review cases and {len(new)} more, {sum(map(bool, deltas))} different cuts')


def case(label, args, wav, probe, timings):
    before = probe()
    trace = render(args)
    after = probe()
    pcm, mel, _, runway, elapsed, total = verify(trace, label, wav)
    timings.append((label, before, after, runway / elapsed))
    if label == 'eleanor/1':
        _, voice, text = args
        assert len(pcm) >= 5 * 48000
        for threads in ('1', '4', '8', '8'):
            raw = sp.check_output([work / 'blood-tts', '--threads', threads, *args],
                                  env=dict(os.environ, BLOOD_THREADS=threads))
            assert raw == pcm, f'different stream with {threads} threads'
        joined = sp.check_output([work / 'blood-tts', '--voice', voice], input=(text + '\n\n' + text).encode())
        assert joined == pcm + bytes(7200) + pcm
        print('PASS O2 first delivery before full generator, repeated bytes at 1/4/8 workers and across paragraphs')
    return mel


# Also verify both actual openings and the default break on the long text.
left, right = TEXTS['long'].split('bridge, ')
for voice in VOICES:
    streams, waves = [], []
    for i, part in enumerate((left + 'bridge,', right)):
        args = ['--voice', voice, part]
        label = f'clause/{voice}/{i+1}'
        wave_part = file_pcm((label, args))
        streams.append(verify(render(args), label, wave_part)[0])
        waves.append(wave_part)
    args = ['--voice', voice, TEXTS['long']]
    assert file_pcm((voice, args)) == bytes(7200).join(waves)
    assert sp.check_output([work / 'blood-tts', *args]) == bytes(7200).join(streams)
print('PASS O2 both default openings, exact joins and matching clause breaks for five voices')


timings = []
with calibrate.probe() as probe:
    probe()
    results = [case(label, args, wav, probe, timings) for (label, args), wav in zip(jobs, files, strict=True)]
    results.pop()  # The 350-phone boundary is separate from the 5 × 6 matrix.

ref = json.loads(Path('docs/kernels.json').read_text())
best = min(min(b, a) for _, b, a, _ in timings)
if ref['calibration'] == calibrate.profile():
    best = min(best, ref['best_ns'])
for label, before, after, ratio in timings:
    status = 'not judged' if max(before, after) > best * 1.15 else 'valid'
    print(f'{label} runway {ratio:.2f}x, calibration ns {before}/{after}: {status}')

assert len(results) == 30
mid = median(results)
assert mid <= 1.5, mid
print(f'PASS O2 30 joined openings, median mel {mid:.4f} dB and exact tails')

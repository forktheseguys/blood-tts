# SPDX-License-Identifier: Apache-2.0
"""Check real pipe progress and compare session PCM with the exact file path."""
import json
import os
from pathlib import Path
import selectors
import statistics
import subprocess as sp
import sys
import wave

import calibrate


work = Path(sys.argv[1])
program = work / 'blood-tts'
env = dict(os.environ, BLOOD_TTS_MODEL=str(work / 'model'))


def wav(text, *options):
    path = work / 'file.wav'
    p = sp.run([program, *options, '-o', path, text], env=env, capture_output=True, check=True)
    assert not p.stdout and not p.stderr
    with wave.open(str(path)) as f:
        assert (f.getframerate(), f.getnchannels(), f.getsampwidth()) == (24000, 1, 2)
        pcm = f.readframes(f.getnframes())
        assert len(pcm) == 2 * f.getnframes() and any(pcm)
        return pcm


def pipe():
    first = 'This sentence is long enough to stand on its own.'
    second = 'Next comes a café.'
    expected = wav(first)
    with sp.Popen([program, '-o', '-'], env=env, stdin=sp.PIPE, stdout=sp.PIPE,
                  stderr=sp.PIPE, bufsize=0) as p, selectors.DefaultSelector() as selector:
        selector.register(p.stdout, selectors.EVENT_READ)
        try:
            # Leave a partial UTF-8 scalar on the far side of the known cut.
            # A second write cannot coalesce with this one: wait for all PCM.
            p.stdin.write((first + ' ' + second).encode()[:-2])
            audio = bytearray()
            while len(audio) < len(expected):
                assert selector.select(45), 'no speech before EOF'
                more = p.stdout.read(4800)
                assert more, p.stderr.read()
                audio.extend(more)
            assert audio == expected and p.poll() is None
            tail, errors = p.communicate(second.encode()[-2:])
            assert p.returncode == 0 and not errors
            assert tail == bytes(7200) + wav(second)
        finally:
            if p.poll() is None:
                p.kill()
    for invalid in (b'\xff', b'x\xc2', b'\xf4\x90\x80\x80', b'\xe1\x80X'):
        p = sp.run([program], input=invalid, env=env, capture_output=True)
        assert p.returncode == 2 and b'UTF-8' in p.stderr and not p.stdout
    print('PASS O7 complete first utterance delivered with stdin open; split UTF-8 and pause exact')


def splits():
    cases = ['Dr. Smith.', 'Hi. Bye!', 'Two dollars.', '3.14 miles.', 'At 9:15 a.m.',
             'One.\r\n\r\nTwo.', 'OK!', 'May 5, 2026.', 'A café.', 'I can’t.',
             '“Fine,” he said.', 'NASA.', 'FBI.', 'Red—blue.', '$4.50.', 'Try… now.',
             'Hello there.', 'Hold on!\n\nWait!', 'On Main St. we met.',
             'Here is a sentence long enough to stand on its own. Next one!']
    (work / 'cases.json').write_text(json.dumps(cases, ensure_ascii=False))
    names = json.loads((work / 'model/config.json').read_text())['voices']['en']
    assert len(cases) == 20 and len(names) == 10
    sp.run([work / 'tests', work, 'splits'], env=env, check=True)
    for i, text in enumerate(cases):
        exact = wav(text, '--speed', '2' if i < 10 else '1.5', '--voice', names[i % 10]['name'])
        assert (work / f'{i}.pcm').read_bytes() == exact, (i, text)
    print('PASS O7 20 texts, random pieces with intervening pulls = whole feeds = WAV; 10 voices')


def memory():
    samples = sp.check_output([work / 'tests', work, 'memory'], env=env, text=True)
    print(samples, end='')
    rows = [list(map(int, row[1:])) for row in map(str.split, samples.splitlines())
            if row[0] == 'memory']
    assert [r[0] for r in rows] == list(range(4, 221, 4))
    # Compare identical shapes after twenty warm-ups. Live bytes fluctuate
    # slightly with worker scheduling. RSS includes reusable malloc pages.
    growth = compare_memory(rows[5:], 10)
    print(f'PASS O6 200 consecutive texts: median live byte change {growth:+}')


def compare_memory(rows, window):
    assert len(rows) >= 2 * window
    assert all(min(r[1:]) > 0 for r in rows)
    rss, live = [statistics.median(r[i] for r in rows[-window:]) -
                 statistics.median(r[i] for r in rows[:window]) for i in [1, 2]]
    assert live <= 65536 and rss <= 16 * 1024**2, ('memory grew: live/RSS', live, rss)
    return live


def example():
    pcm = sp.check_output([work / 'example'], env=env)
    assert pcm == wav('Hello there.')
    print('PASS O7 library example: PCM, reuse and cross-thread cancel')


def cancellations():
    ref = json.loads(Path('docs/kernels.json').read_text())
    samples = []
    memory_rows = {'stopped': [], 'dropped': []}
    profile = calibrate.profile()
    with calibrate.probe() as probe, sp.Popen([work / 'tests', work, 'cancel'],
                                              stdin=sp.PIPE, stdout=sp.PIPE,
                                              bufsize=0, env=env) as p:
        try:
            probe()  # create the calibration threads before the first bracket
            for line in p.stdout:
                if line == b'ready\n':
                    before = probe()
                    p.stdin.write(b'1')
                    reply = p.stdout.readline()
                    if reply == b'miss\n':
                        print('Late signal; repeating missed trial')
                        continue
                    after = probe()
                    p.stdin.write(b'1')
                    tag, index, delay, elapsed = reply.split()
                    assert tag == b'cancel' and int(index) == len(samples)
                    assert int(delay) > 0 and int(elapsed) > 0
                    samples.append((int(delay), int(elapsed), before, after))
                else:
                    print(line.decode(), end='')
                    label, *values = line.decode().split()
                    memory_rows[label].append(list(map(int, values)))
            assert p.wait() == 0
        finally:
            if p.poll() is None:
                p.kill()
    assert len(samples) == 50 and len(memory_rows['stopped']) == 10 and len(memory_rows['dropped']) == 12
    for rows in memory_rows.values():
        compare_memory(rows, 3)
    best = min(min(b, a) for _, _, b, a in samples)
    if profile == ref['calibration']:
        best = min(best, ref['best_ns'])
    valid = []
    for delay, elapsed, before, after in samples:
        ok = max(before, after) <= 1.15 * best
        if ok:
            valid.append(elapsed)
        print('cancel ns: delay, return, before, after', delay, elapsed, before, after,
              'valid' if ok else 'not judged')

    def p95(ns):
        return sorted(ns)[(95 * len(ns) - 1) // 100] / 1e6

    print(f'PASS O4 50 active cancellations including 350 phones and the next utterance; '
          f'12 partial drops; p95 all {p95([v[1] for v in samples]):.3f} ms')
    if valid:
        print(f'Calibrated p95 {p95(valid):.3f} ms ({len(valid)} valid)')
        assert p95(valid) < 50
    else:
        print('Calibrated p95: not judged (busy Mac)')


def work_bounds():
    text = 'go ' * 87 + 'a'
    data = sp.check_output([work / 'proof', work, 'proof', text], env=env)
    exact = wav(text, '--speed', '2')
    offset = int.from_bytes(data[:4], 'little')
    assert data[4:4+len(exact)] == exact
    pcm = data[4+len(exact):]
    assert pcm == sp.check_output([program, '--speed', '2', text], env=env)
    end = (offset + 720) * 2
    assert 0 < offset and end < len(exact) == len(pcm)
    assert pcm[:end] != exact[:end] and pcm[end:] == exact[end:]
    print('PASS O4 350 phones: single-worker poll budgets held through the last sample, full decode and stream exact')


pipe()
work_bounds()
example()
splits()
cancellations()
memory()

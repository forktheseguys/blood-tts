# SPDX-License-Identifier: Apache-2.0
"""Compare two commands delivering raw signed 16-bit mono PCM or PCM WAV to stdout."""
import argparse
from array import array
import json
import math
import os
from pathlib import Path
import re
import selectors
import shlex
import signal
from statistics import median
import struct
import subprocess
import sys
import tempfile
import time

import calibrate

HERE = Path(__file__).resolve().parent
TEXTS = json.loads((HERE / 'texts.json').read_text())
METRICS = ('first_byte_ms', 'audible_ms', 'whole_ms', 'cpu_ms', 'rss_bytes', 'samples')
KERNELS = HERE.parent / 'docs/kernels.json'


def local_environment():
    for key in ('XDG_CACHE_HOME', 'TMPDIR'):
        if not os.environ.get(key):
            directory = HERE.parent / '.blood-cache' / key.lower()
            directory.mkdir(parents=True, exist_ok=True)
            os.environ[key] = str(directory)


def pcm_bytes(data):
    """Find the first PCM byte, including in an unseekable, open-ended RIFF stream."""
    if not data.startswith(b'RIFF'):
        return 0
    if data[8:12] != b'WAVE':
        raise ValueError('invalid WAV')
    offset, fmt = 12, None
    while offset + 8 <= len(data):
        kind, size = struct.unpack_from('<4sI', data, offset)
        offset += 8
        if kind == b'fmt ':
            fmt = data[offset:offset+16]
        if kind == b'data':
            if fmt != struct.pack('<HHIIHH', 1, 1, 24000, 48000, 2, 16):
                raise ValueError('expected mono 24 kHz 16-bit PCM WAV')
            if size not in (0, 0xffffffff, len(data) - offset):
                raise ValueError('wrong WAV data length')
            return offset
        offset += size + (size & 1)
    raise ValueError('missing WAV data')


def capture(command, text, deadline):
    def remaining():
        return None if deadline is None else max(0, deadline - time.monotonic())

    data, arrivals = bytearray(), []
    env = dict(os.environ, LC_ALL='C')  # /usr/bin/time must print decimal points.
    with tempfile.TemporaryFile() as err, selectors.DefaultSelector() as ready:
        start = time.perf_counter_ns()
        with subprocess.Popen(['/usr/bin/time', '-l', *command, text], stdin=subprocess.DEVNULL,
                              stdout=subprocess.PIPE, stderr=err, env=env, start_new_session=True) as proc:
            try:
                ready.register(proc.stdout, selectors.EVENT_READ)
                while True:
                    if remaining() == 0 or not ready.select(remaining()):
                        raise TimeoutError
                    chunk = os.read(proc.stdout.fileno(), 65536)
                    now = time.perf_counter_ns()
                    if not chunk:
                        break
                    data.extend(chunk)
                    arrivals.append((len(data), (now - start) / 1e6))
                proc.wait(timeout=remaining())
            except (TimeoutError, subprocess.TimeoutExpired):
                return {'incomplete': 'budget'}
            finally:
                # The timer and producer are in a separate session, outside Ctrl-C's group.
                if proc.returncode is None:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
            whole = (time.perf_counter_ns() - start) / 1e6
        err.seek(0)
        log = err.read().decode(errors='replace')
    row = {'whole_ms': whole}
    if arrivals:
        row['first_byte_ms'] = arrivals[0][1]
    cpu = re.findall(r'([\d.]+) user\s+([\d.]+) sys', log)
    rss = re.findall(r'(\d+)\s+maximum resident set size', log)
    if cpu and rss:
        row.update(cpu_ms=round(sum(map(float, cpu[-1])) * 1000, 3), rss_bytes=int(rss[-1]))
    if proc.returncode:
        return dict(row, error=f'exit {proc.returncode}: {log.splitlines()[0] if log else ""}')
    if not cpu or not rss:
        return dict(row, error='missing /usr/bin/time -l report')
    return sound_metrics(row, data, arrivals)


def sound_metrics(row, data, arrivals):
    try:
        offset = pcm_bytes(data)
        pcm = array('h', data[offset:])
    except ValueError as exc:
        return dict(row, error=str(exc))
    if not pcm:
        return dict(row, error='empty output')
    if sys.byteorder == 'big':
        pcm.byteswap()
    row['samples'] = len(pcm)
    peak = max(abs(min(pcm)), max(pcm))
    if not peak:
        return dict(row, error='silent output')
    onset = next(i for i, x in enumerate(pcm) if abs(x) * 100 > peak)
    first = next(t for n, t in arrivals if n > offset)
    return dict(row, first_pcm_ms=first, onset=onset, audible_ms=first + onset / 24)


def stats(values):
    values = sorted(values)
    return [median(values), values[math.ceil(0.95 * len(values)) - 1]]


def summarize(data):
    rows = data['samples']
    readings = [r[k] for r in rows for k in ('before_ns', 'after_ns')]
    if data['known_best_ns'] is not None:
        readings.append(data['known_best_ns'])
    best = data['best_ns'] = min(readings, default=None)
    # Discovering a faster baseline also disqualifies earlier, busy samples.
    groups = {f'{p}/{case}': [] for case in TEXTS for p in 'AB'}
    for r in rows:
        if max(r['before_ns'], r['after_ns']) * 100 > best * 115:
            status = 'not judged'
        elif 'incomplete' in r:
            status = 'incomplete'
        elif 'error' in r:
            status = 'failed'
        else:
            status = 'warm-up' if r['warmup'] else 'valid'
        r['status'] = status
        groups[r['group']].append(r)
    summary = data['summary'] = {}
    for key, group in groups.items():
        valid = [r for r in group if r['status'] == 'valid']
        summary[key] = {s: sum(r['status'] == s for r in group)
                        for s in ('valid', 'not judged', 'failed', 'warm-up', 'incomplete')}
        if valid:
            for field in METRICS:
                summary[key][field] = stats([r[field] for r in valid])
    data['complete'] = all(g['valid'] >= data['target'] and not g['failed'] for g in summary.values())
    data['start_ms'] = {}
    for p in 'AB':
        a, b = summary[p+'/short'], summary[p+'/long']
        if a['valid'] and b['valid'] and b['samples'][0] > a['samples'][0]:
            slope = (b['whole_ms'][0] - a['whole_ms'][0]) / (b['samples'][0] - a['samples'][0])
            data['start_ms'][p] = a['whole_ms'][0] - a['samples'][0] * slope


def save(path, data):
    # Each successful replace leaves a standalone report, even between A and B.
    with tempfile.NamedTemporaryFile('w', dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            json.dump(data, f, allow_nan=False, separators=(',', ':'))
            f.write('\n')
            f.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def collect(commands, path, probe, *, target=30, budget=None, known=None, profile=None):
    deadline = None if budget is None else time.monotonic() + budget
    data = dict(commands=commands, texts=TEXTS, samples=[], target=target,
                calibration=profile, known_best_ns=known)
    summarize(data)
    if path.is_symlink() or (path.exists() and (not path.is_file() or not os.access(path, os.W_OK))):
        raise ValueError('not a writable regular file')
    save(path, data)  # exercise the actual output path BEFORE any program starts
    warmup = True
    while not data['complete']:
        for case, text in TEXTS.items():
            if all(data['summary'][p+'/'+case]['valid'] >= target for p in 'AB'):
                continue
            for p, cmd in zip('AB', commands):
                if deadline is not None and time.monotonic() >= deadline:
                    return data
                before = probe()
                if deadline is not None and time.monotonic() >= deadline:
                    return data
                row = capture(cmd, text, deadline)
                after = probe()
                row.update(group=p+'/'+case, warmup=warmup, before_ns=before, after_ns=after)
                data['samples'].append(row)
                summarize(data)
                save(path, data)
                if row['status'] == 'failed' or 'incomplete' in row:
                    return data
        warmup = False
    return data


def table(data):
    lines = ['| Case | Counts | Speech (s) | Byte (ms) | Audible (ms) | Whole (ms) | CPU (ms) | RSS (MB) |',
             '|---|---|---:|---:|---:|---:|---:|---:|']
    for name, g in data['summary'].items():
        line = f"| {name} | {g['valid']} valid, {g['not judged']} not judged, {g['failed']} failed |"
        if g['valid']:
            line += f" {g['samples'][0] / 24000:.2f} |"
            for key in METRICS[:-1]:
                unit = 1e6 if key == 'rss_bytes' else 1
                lo, hi = g[key]
                line += f' {lo/unit:.2f}/{hi/unit:.2f} |'
        else:
            line += ' — |' * 6
        lines.append(line)
    for p, value in data['start_ms'].items():
        lines.extend(['', f'Estimated start for {p}: {value:.2f} ms.'])
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('-o', '--output', type=Path, required=True)
    parser.add_argument('--budget', type=float, help='stop after this many seconds; report partial counts')
    parser.add_argument('--runs', type=int, default=30, help='valid samples per group (minimum 30)')
    parser.add_argument('commands', nargs=2, help='quoted command; one text argument is appended')
    args = parser.parse_args()
    if args.runs < 30 or (args.budget is not None and not 0 <= args.budget < math.inf):
        parser.error('need at least 30 runs and a finite nonnegative budget')
    try:
        commands = [shlex.split(cmd) for cmd in args.commands]
    except ValueError as exc:
        parser.error(str(exc))
    if not all(commands):
        parser.error('expected two nonempty commands')
    local_environment()
    profile = calibrate.profile()
    known = None
    if KERNELS.exists():
        ref = json.loads(KERNELS.read_text())
        if ref['calibration'] == profile:
            known = ref['best_ns']
    try:
        with calibrate.probe() as probe:
            data = collect(commands, args.output, probe, budget=args.budget, target=args.runs,
                           known=known, profile=profile)
    except (OSError, ValueError) as exc:
        parser.error(f'{args.output}: {exc}')
    print(table(data))
    if any(g['failed'] for g in data['summary'].values()):
        sys.exit(data['samples'][-1]['error'])
    if not data['complete']:
        print('Time budget exhausted; partial results only.')


if __name__ == '__main__':
    def interrupted(signum, frame):
        raise SystemExit(128 + signum)  # unwind capture before exiting

    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, interrupted)
    main()

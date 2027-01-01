# SPDX-License-Identifier: Apache-2.0
"""Run the shipped instructions and exercise the resulting program, without playback."""
import json
import os
from pathlib import Path
import re
import shutil
import subprocess as sp
import sys
import wave


PROGRAM = 'out/blood-tts'
MODEL = Path('models/kitten')
HELLO = 'Hello there.'


def run(*args, data=b'', status=0, env=None):
    p = sp.run([PROGRAM, *args], input=data, capture_output=True, env=env)
    assert p.returncode == status, (args, p.returncode, p.stderr)
    if status:
        assert not p.stdout and p.stderr.endswith(b'.\n') and p.stderr.count(b'\n') == 1, (args, p.stderr)
        return p.stderr.decode()
    assert not p.stderr, (args, p.stderr)
    return p.stdout


def options():
    missing = dict(os.environ, BLOOD_TTS_MODEL='absent')
    help_text = run('--help', env=missing).decode()
    for flag in ('-o FILE', '--voice NAME', '--speed', '--threads', '--model', '--voices', '--help',
                 '--version', '--prepare', '--clauses', '--own-level', '0.5', '24 kHz', 'little-endian', 'standard input', 'BLOOD_TTS_MODEL'):
        assert flag in help_text, flag
    assert run('--version', env=missing).startswith(b'blood-tts 0.')
    assert 'model' in run(HELLO, status=1, env=missing).lower()
    assert 'model' in run('--model', 'absent', HELLO, status=1).lower()
    voices = json.loads((MODEL / 'config.json').read_text())['voices']['en']
    listing = run('--model', MODEL, '--voices', env=missing).decode().splitlines()
    assert len(voices) == 10 and listing == [v['name'] + '\t' + v['description'] for v in voices]
    error = run('--voice', 'Nobody', HELLO, status=2)
    assert 'voice' in error.lower() and all(v['name'] in error for v in voices), error
    for speed in ('', 'bad', '--3', '2.0000001', '0.499999999', 'NaN', 'inf', '-2', '.49', '0', '2.1', '1x', '1e9999'):
        error = run('--speed', speed, HELLO, status=2)
        assert 'speed' in error.lower() and '0.5' in error and '2' in error, error
    for args in (['--unknown'], ['--threads', '0'], ['--model'], ['-o'], ['--speed'], ['--voice']):
        run(*args, status=2)
    for value in ('0', '4', 'two'):
        run('--clauses', value, HELLO, status=2)
    for args in ([HELLO], ['--voices'], ['-o', '-'], ['--own-level'], ['--clauses', '2'], ['--speed', '1'], ['--voice', 'Iris']):
        run('--prepare', *args, status=2)
    print('D9: model selection, help, version, ten voices, unknown voice and invalid rates')


def damage():
    # Corrupt only our private install. A low-bit flip in the middle of
    # the checkpoint usually leaves a perfectly well formed finite tensor.
    paths = ['config.json', 'english.lex', 'voices_en.npz', 'vocab.json',
             'g2p/cmu_misaki_us.json', 'g2p/g2p_bart_en_us/config.json',
             'g2p/g2p_bart_en_us/model.safetensors', 'kitten_tts_2_nano_en.safetensors']
    for name in paths:
        path = MODEL / name
        assert not path.is_symlink() and path.stat().st_nlink == 1, path
        with path.open('r+b') as file:
            end = file.seek(0, 2)
            pos = end // 2
            file.seek(pos)
            byte = file.read(1)[0]
            file.seek(pos)
            file.write(bytes([byte ^ 1]))
            file.flush()
            try:
                assert 'model' in run(HELLO, status=1).lower(), name
                if name == 'config.json':
                    run('--voices', status=1)
            finally:
                file.seek(pos)
                file.write(bytes([byte]))
            file.seek(end - 1)
            last = file.read(1)
            file.truncate(end - 1)
            try:
                assert 'model' in run(HELLO, status=1).lower(), name
            finally:
                file.seek(end - 1)
                file.write(last)
    print('D9: single-bit damage and truncation in all eight installed files')


def input_output(pcm):
    for text in ('', '  ', '👋🏽', '...', '?!'):
        assert 'text' in run(text, status=2).lower()
        assert 'text' in run(data=text.encode(), status=2).lower()
        assert 'text' in run('-o', 'empty.wav', text, status=2).lower()
    assert not Path('empty.wav').exists()
    for path in ('absent/no.wav', '.'):
        assert 'output' in run('-o', path, HELLO, status=1).lower()
    assert run('-o', '-', '--', HELLO) == pcm == run('--threads', '1', HELLO)
    assert len(run('--speed', '0.5', HELLO)) > len(pcm) > len(run('--speed', '2', HELLO))
    assert run('--voice', 'iRiS', HELLO) == run('--voice', 'Hushed museum guide (female)', HELLO) != pcm
    master, slave = os.openpty()
    try:
        os.set_blocking(slave, False)
        p = sp.run([PROGRAM, HELLO], stdout=slave, stderr=sp.PIPE)
        assert p.returncode == 2 and b'-o' in p.stderr and p.stderr.count(b'\n') == 1, p
    finally:
        os.close(slave)
        os.close(master)
    read, write = os.pipe()
    os.close(read)
    try:
        for args in ([HELLO], ['--voices']):
            p = sp.run([PROGRAM, *args], stdout=write, stderr=sp.PIPE)
            assert p.returncode == 0 and not p.stderr, p
    finally:
        os.close(write)
    print('D9: empty input, unwritable output, PCM, rates, terminal guard and quiet closed pipe')


def wav(path):
    with wave.open(path) as f:
        assert (f.getframerate(), f.getnchannels(), f.getsampwidth()) == (24000, 1, 2)
        pcm = f.readframes(f.getnframes())
        assert len(pcm) == f.getnframes() * 2 and len(pcm) > 24000 and any(pcm), path
        return pcm


def readme_figures(text, pcm):
    alt = dict(re.findall(r'<img src="assets/readme/(\w+)\.webp"[^>]*alt="([^"]+)"', text))
    size = Path(PROGRAM).stat().st_size
    assert f'{size / 1_000_000:.2f} MB' in alt['numbers'], size
    sentence = 'The train arrives before noon.'
    assert sentence in alt['voices']
    for row in run('--voices').decode().splitlines():
        name = row.split('\t')[0]
        seconds = len(run('--voice', name, sentence)) / 48000
        assert f'{name} {seconds:g} s' in alt['voices'], (name, seconds)
    samples = len(pcm) // 2
    chunks, tail = divmod(samples, 2400)
    assert chunks == 9 and 'nine chunks of 100 ms' in alt['stream']
    assert f'one of {tail / 24:g} ms, or {samples:,} samples' in alt['stream'], (tail, samples)
    print('README figures: program size, ten voice durations and greeting chunks')


def readme():
    # All commands are complete single lines. A new fence must not go untested.
    text = Path('README.md').read_text()
    blocks = re.findall(r'^```sh\n(.*?)^```$', text, re.M | re.S)
    assert blocks and text.count('```') == 2 * len(blocks), 'Expected only shell blocks'
    shown = []
    for block in blocks:
        for command in block.splitlines():
            if not command.strip():
                continue
            print('+', command, flush=True)
            shown.append(sp.check_output(['sh', '-ec', command], stdin=sp.DEVNULL))
    for flag in ('--help', '--version', '--voices'):
        assert run(flag) in shown, flag
    pcm = wav('hello.wav')
    assert len(pcm) == 22920 * 2 and Path('hello.pcm').read_bytes() == pcm
    readme_figures(text, pcm)
    assert wav('train.wav') == run('--voice', 'Iris', '--speed', '1.1', 'The next train leaves at 3:45pm.')
    print('README: installed pinned model, built program and ran commands; WAV and stdin stream agree')
    examples = sorted(path for path in Path('examples').rglob('*') if path.is_file())
    assert Path('examples/speak.blood') in examples
    for path in examples:
        assert path.suffix == '.blood', f'No runner for {path}'
        binary = f'out/{path.stem}'
        assert f'{binary} > {path.stem}.pcm' in text
        assert Path(f'{path.stem}.pcm').read_bytes() == pcm, path
        print('Built and ran example:', path)
    return pcm


def install_order(pcm):
    # The README fetched the model first in a checkout with no program.
    cache = MODEL / 'speech.pack'
    assert cache.is_file() and run(HELLO) == pcm, 'build did not prepare the model'
    # Now build before fetching, with no default model in sight.
    saved = MODEL.rename('saved model')
    sp.run(['sh', 'build.sh'], check=True)
    assert not MODEL.exists()
    other = Path('another model')
    sp.run(['sh', 'tools/get-model.sh', other], check=True)
    assert (other / 'speech.pack').is_file() and run('--model', other, HELLO) == pcm
    assert not MODEL.exists()
    saved.rename(MODEL)
    cache.unlink()  # Exercise the original unpacked path too.
    MODEL.chmod(0o555)
    try:
        build = sp.run(['sh', 'build.sh'], check=True, capture_output=True, text=True)
        assert len(build.stderr.splitlines()) == 1 and 'read-only' in build.stderr
        assert not cache.exists() and run(HELLO) == pcm
    finally:
        MODEL.chmod(0o755)
    print('Automatic preparation: both install orders and a custom folder')


def clauses():
    texts = json.loads(Path('tools/texts.json').read_text())
    long = texts['long']
    separated = long.replace('bridge, ', 'bridge,\n\n')
    triple = '; '.join([texts['medium'][:-1] + ' on your way to the station'] * 3) + '.'
    args = ['--voice', 'Iris']
    for output in ([], ['-o', '/dev/stdout']):
        cmd = args + output
        for text in (texts['short'], texts['medium'], long.replace(',', '')):
            assert run(*cmd, text) == run(*cmd, '--clauses', '1', text)

        def render(text, *flags):
            raw = run(*cmd, *flags, text)
            return raw[44:] if output else raw

        for text, paragraphs in ((long, separated), (triple, triple.replace('; ', ';\n\n'))):
            parts = [render(part, '--clauses', '1') for part in paragraphs.split('\n\n')]
            # Keep each natural release and attack. Only actual sentence
            # boundaries get another 150 ms of silence.
            assert render(text) == b''.join(parts) != render(text, '--clauses', '1')
            assert render(paragraphs, '--clauses', '1') == bytes(7200).join(parts)
        forced = texts['medium'].replace(', ', ',\n\n')
        assert render(texts['medium'], '--clauses', '2') == b''.join(
            render(part, '--clauses', '1') for part in forced.split('\n\n'))
        default = run(*cmd, long)
        for n in ('1', '4', '8'):
            assert run(*cmd, '--threads', n, data=long.encode()) == default
    print('Automatic clauses: marked long sentence only, identical splits for file, stream and thread counts')


def interrupted_prepare():
    # Model an interrupted atomic write without depending on signal timing.
    old = sp.Popen(['true'])
    assert old.wait() == 0
    stem = '.speech.pack.blood-tmp-'
    orphan = MODEL / f'{stem}{old.pid}-1'
    orphan.write_bytes(b'partial')
    live = MODEL / f'{stem}{os.getpid()}-2'
    live.write_bytes(b'active')
    other = MODEL / f'{stem}{old.pid}-3.keep'
    other.touch()
    link = MODEL / f'{stem}{old.pid}-4'
    link.symlink_to(live.name)
    writers = [sp.Popen([PROGRAM, '--prepare']) for _ in range(2)]
    assert [p.wait(timeout=30) for p in writers] == [0, 0]
    assert not orphan.exists() and live.read_bytes() == b'active'
    assert other.is_file() and link.is_symlink()
    for path in (live, other, link):
        path.unlink()
    print('Prepared: concurrent writers, abandoned staging file and live owner')


def prepared(pcm):
    path = MODEL / 'speech.pack'
    assert not path.exists()
    text = json.loads(Path('tools/texts.json').read_text())['medium']
    before = run('--voice', 'Iris', text)
    assert run('--prepare', '--threads', '1') == b''
    interrupted_prepare()
    assert path.is_file() and run(HELLO) == pcm
    for n in ('1', '4', '8'):
        assert run('--voice', 'Iris', '--threads', n, text) == before
    assert run('--clauses', '3', HELLO) == pcm
    split = run('--voice', 'Iris', '--clauses', '2', text)
    assert split != before and split == run('--voice', 'Iris', '--clauses', '2', data=text.encode())
    run('--voice', 'Iris', '--clauses', '2', '-o', 'clauses.wav', text)
    assert wav('clauses.wav') == split  # Both clauses are below the preview threshold.
    for offset in (0, path.stat().st_size // 2, path.stat().st_size - 1):
        with path.open('r+b') as f:
            f.seek(offset)
            b = f.read(1)
            f.seek(offset)
            f.write(bytes([b[0] ^ 1]))
            f.flush()
            error = run(HELLO, status=1).lower()
            assert 'model' in error and '--prepare' in error
            f.seek(offset)
            f.write(b)
    with path.open('r+b') as f:
        f.truncate(path.stat().st_size - 1)
    assert '--prepare' in run(HELLO, status=1)
    path.write_bytes(b'')
    assert '--prepare' in run(HELLO, status=1)
    assert run('--prepare') == b'' and run(HELLO) == pcm
    damage()  # A valid cache must not mask a damaged source.
    path.unlink()
    assert run(HELLO) == pcm
    print('Prepared: identical streams, thread limits, cache and source damage, fallback')


def offline(pcm):
    profile = '(version 1)(allow default)(deny network*)'
    p = sp.run(['/usr/bin/sandbox-exec', '-p', profile, PROGRAM, '-o', 'offline.wav', HELLO],
               capture_output=True)
    assert p.returncode == 0 and not p.stdout and not p.stderr, p
    assert wav('offline.wav') == pcm
    print('Offline: sandbox-exec denied network access; identical speech')


def main(work, source):
    # No prebuilt executable, default model or example output may mask a
    # missing step. Never modify a user's installation when testing damage.
    root = Path(work) / 'clean checkout'
    root.mkdir()
    for name in sp.check_output(['git', 'ls-files', '-z']).decode().split('\0')[:-1]:
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(name, target)
    os.environ.pop('BLOOD_TTS_MODEL', None)
    lab = Path(os.environ.pop('BLOOD_TTS_LAB')).resolve()
    os.environ['PATH'] = str(lab / 'toolchain/v0.0.23') + os.pathsep + os.environ['PATH']
    os.environ['TMPDIR'] = str(root.parent.resolve())
    os.environ['BLOOD_TTS_BASE_URL'] = 'file://' + str(Path(source).resolve())
    os.chdir(root)
    pcm = readme()
    install_order(pcm)
    options()
    damage()
    input_output(pcm)
    offline(pcm)
    prepared(pcm)
    clauses()


if __name__ == '__main__':
    main(*sys.argv[1:])

# SPDX-License-Identifier: Apache-2.0
"""Exercise the loaded model, not just individual convolution tiles."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess as sp
import sys

from measure import TEXTS


def trace(work, blood):
    # As in the streaming check, instrument only a disposable copy.
    root = work / 'src'
    for folder in ('voice', 'app'):
        shutil.copytree(folder, root / folder)
    for name in ('workspace.blood', 'package.lock'):
        shutil.copy(name, root)

    def append(path, marker, code):
        path = root / path
        src = path.read_text()
        assert src.count(marker) == 1, marker
        path.write_text(src.replace(marker, marker + code))

    # Seal the checkpoint just before returning the fully prepared model.
    tensors = 'voice/tensors.blood'
    append(tensors, 'pub struct Tensors {', '\n    priv sealed: std.sync.Atomic<bool>')
    append(tensors, 'Tensors { index,', ' sealed: std.sync.Atomic.new(false),')
    append(tensors, 'pub fn Tensors.f32(t: Tensors, name: str) -> [f32] fails { ModelError } {',
           '\n    if t.sealed.load(.Acquire) { fail .Invalid("weights read after load") }')
    append('voice/packed.blood', 'pub fn Tensors.tile_offset(t: Tensors, name: str, dims: [u64]) -> u64 fails { ModelError } {',
           '\n    if t.sealed.load(.Acquire) { fail .Invalid("tile read after load") }')
    append('voice/speech.blood', 'priv fn pack_sides(weights: Tensors, threads: u64) -> (voice.net.TextSide, voice.net.SoundSide)\n'
           '    needs { std.tasks.Tasks } fails { ModelError } {', '\n    defer weights.sealed.store(true, .Release)')
    sp.run([blood, 'build', 'app.main', '-o', work / 'trace'], check=True, cwd=root)
    text = TEXTS['medium'] + ' ' + TEXTS['short']
    (work / 'model' / 'speech.pack').unlink(missing_ok=True)
    cmd = [work / 'trace', '--voice', 'iris', text]
    plain = sp.check_output(cmd)
    sp.run([work / 'trace', '--prepare'], check=True)
    assert plain and sp.check_output(cmd) == plain
    print('No checkpoint reads on preview, continuation or next sentence')


def bytes_at(work, threads, text, file):
    path = work / 'speech.wav'
    args = [work / 'blood-tts', '--voice', 'iris', '--threads', str(threads)]
    if file:
        args.extend(['-o', path])
    raw = sp.check_output([*args, text], env=dict(os.environ, BLOOD_THREADS=str(threads)))
    return path.read_bytes() if file else raw


work = Path(sys.argv[1])
trace(work, sys.argv[2])
for file in (False, True):
    text = TEXTS['medium'] if not file else TEXTS['short']
    expected = bytes_at(work, 1, text, file)
    assert len(expected) > 24000 and any(expected[44:])
    if file:
        # Cross-thread agreement alone cannot catch a change shared by all
        # workers. Reuse an existing transcribed case, not a new golden file.
        cases = json.loads(Path('tests/audio.json').read_text())
        case = next(row for row in cases if row['text'] == text and row['voice'] == 'iris')
        assert hashlib.sha256(expected).hexdigest() == case['expected']['sha256'], 'changed Iris WAV'
    for n in (4, 6, 8):
        assert bytes_at(work, n, text, file) == expected, (file, n)
print('Identical PCM stream and identical WAV across 1/4/6/8 workers')

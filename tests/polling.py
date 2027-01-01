# SPDX-License-Identifier: Apache-2.0
"""Count actual work between atomic polls, independent of scheduler stalls.

Only instrument a fresh, extra build. No changes to the normal binaries,
no hooks or counters in the product. One worker gives the longest contiguous
job and prevents a poll by another worker from resetting the counter.
"""
from pathlib import Path
import shutil
import sys


# Charge each visit to the indicated hot operation. Bounds are per poll, not
# averages. A missing marker (e.g. after changing a kernel) requires re-audit.
operations = {
    'conv': [('let start = t * win.stride', 1)],  # up to 4 rows per tile
    'six': [('six(f, x[a..', 32)],  # up to 6 * 2048 * 32 * 16 multiply-adds
    'attention': [('let at = t * c', 1), ('let start = h * head', 1), ('let z = load4(hidden, i)', 1024),
                  ('let k0 = k[i * width', 32), ('probability(mut scores[t * keys..', 1),
                  ('let at = j * width + c * 16', 512)],
    'lstm': [('one(recurrent, h', 1)],
    # Adaptive affine and snake now run in this same row, under the tighter one-row limit.
    'norm': [('mean += x[base', 4096), ('let v = x[base', 4096),
             ('let values = load4(x, base', 1024), ('let samples = load4(x, base', 1024),
             ('let src = (job', 1)],
    'source': [('let x = std.num.max', 256), ('let z = rng.normal_f32()', 256)],
    'spectrum': [('padded.push(x[i])', 16384), ('let r: f32', 256),
                 ('let gain: f32', 256), ('dst[s] /= env[s]', 16384)],
    'block': [('let row = if up', 128)],
    'win': [('for part in 0..width / c {', 1), ('win_product(matrices[i]', 1), ('let off = t * c + j', 24)],
    'snake': [('let at = row * c + group', 128), ('let tile = src[t /', 1), ('store4(load4(y, i * 4)', 4096)],
    'generator': [('let src = right[job * n + j]', 1), ('let avg = (load4', 4096),
                  ('let v = load4(coarse', 4096),
                  ('for k in 0..11 {', 256)],
    'transposed': [('let pos = job', 1), ('let at = (row - first) * f.inputs', 1)],
}


def instrument(root):
    target = root / 'voice/session.blood'
    source = target.read_text()
    source = source.replace('priv flag: std.sync.Atomic<bool>', '''priv flag: std.sync.Atomic<bool>
        priv active: std.sync.Atomic<bool>
        priv work: std.sync.Atomic<u64>''').replace('Stop { flag:', '''Stop {
        active: std.sync.Atomic.new(false), work: std.sync.Atomic.new(0u64), flag:''')
    source = source.replace('s.stop.flag.store(false', '''s.stop.active.store(true, .Relaxed)
        s.stop.flag.store(false''').replace('stop.flag.load(.Acquire)', '''let cancelled = stop.flag.load(.Acquire)
    stop.work.store(0, .Relaxed)
    cancelled''')
    source += '''
pub fn Stop.within(stop: Stop, limit: u64) -> bool {
    stop.active.load(.Relaxed) &&
        stop.work.fetch_add(1, .Relaxed) < limit
}
'''
    # D6 deliberately changes the opening. Capture the full pre-mix result
    # as well, so the existing all-sample file comparison still covers it.
    source = source.replace('priv wave: Vec<f32>', '''priv wave: Vec<f32>
        priv proof: std.bytes.Bytes''').replace('gap: 0,', 'proof: std.bytes.Bytes.new(), gap: 0,')
    source += '''
pub fn Session.proof(s: Session) -> std.bytes.Bytes {
    s.state.with { mut t => std.mem.replace(mut t.proof, std.bytes.Bytes.new()) }
}
'''
    target.write_text(source)
    early = root / 'voice/early.blood'
    early.write_text(early.read_text().replace('    for i in 0..720 {', '''    t.proof.push_u32_le(offset.to_u32())
    append_pcm(mut t.proof, exact)
    for i in 0..720 {'''))
    driver = root / 'app/session.blood'
    driver.write_text(driver.read_text().replace('    std.sys.Stdio.write_out(pcm.view_of())?',
        '''    std.sys.Stdio.write_out(single.proof().view_of())?
            std.sys.Stdio.write_out(pcm.view_of())?'''))
    for module, checks in operations.items():
        path = root / f'voice/net/{module}.blood'
        code = path.read_text()
        for marker, bound in checks:
            assert code.count(marker) == 1, (module, marker)
            # Charge a Fourier frame once, outside its fixed 11-bin loop.
            if module == 'spectrum' and bound == 256:
                before = code.rindex('for k in 0..11 {', 0, code.index(marker))
            else:
                before = code.index(marker)
            code = code[:before] + f'assert stop.within({bound})\n' + code[before:]
        path.write_text(code)


if __name__ == '__main__':
    work = Path(sys.argv[1])
    root = work / 'instrumented'
    shutil.copytree(work / 'src', root)
    instrument(root)

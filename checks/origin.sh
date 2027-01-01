# SPDX-License-Identifier: Apache-2.0
set -eu
export LC_ALL=C.UTF-8
py=${BLOOD_TTS_LAB:-$HOME/Projects/blood-tts-lab}/py/venv/bin/python
[ -x "$py" ] || { echo "Missing required file: $py" >&2; exit 2; }
"$py" - <<'PY'
import os, subprocess, sys
from pathlib import Path

restricted = [str(Path.home()).lower(), *os.environ.get('BLOOD_TTS_PRIVATE', '').lower().split()]

os.chdir(subprocess.check_output(['git', 'rev-parse', '--show-toplevel'], text=True).rstrip('\n'))
bad = False
for raw in subprocess.check_output(['git', 'ls-files', '-z']).split(b'\0')[:-1]:
    path = Path(os.fsdecode(raw))
    if any(p.is_symlink() for p in reversed(path.parents)):
        sys.exit(f'{path}: cannot scan through a directory symlink')
    text = os.readlink(path) if path.is_symlink() else path.read_text(errors='replace')
    if any(part in str(path).lower() or part in text.lower() for part in restricted):
        print(f'{path}: restricted name or path', file=sys.stderr)
        bad = True
sys.exit(int(bad))
PY

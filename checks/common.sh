# SPDX-License-Identifier: Apache-2.0
# Source from the repository root.
set -eu
export LC_ALL=C.UTF-8
ROOT=$(pwd -P)
LAB=${BLOOD_TTS_LAB:-$HOME/Projects/blood-tts-lab}
BLOOD=$LAB/toolchain/v0.0.23/blood
PY=$LAB/py/venv/bin/python
MODEL=$LAB/model/kitten
export HF_HOME="$LAB/caches/hf"
export XDG_CACHE_HOME=${XDG_CACHE_HOME:-"$ROOT/.blood-cache/cache"}
export TMPDIR=${TMPDIR:-"$ROOT/.blood-cache/tmp"}

need() {
    for file do
        if [ ! -f "$file" ]; then
            echo "Missing required file: $file" >&2
            exit 2
        fi
    done
}

# Blood 0.0.23 refuses an object cache inside its workspace. Keep the
# runner's TMPDIR; use a private, disposable LAB directory for Blood.
scratch() {
    mkdir -p "$TMPDIR" "$LAB/work/foundation"
    work=$(mktemp -d "$LAB/work/foundation/test.XXXXXXXX")
    trap 'rm -rf "$work"' EXIT
    export XDG_CACHE_HOME="$work/cache"
}

lint() (
    need "$BLOOD" "$PY"
    scratch
    "$BLOOD" check
    "$BLOOD" lint
    "$PY" - <<'PY'
from pathlib import Path
import subprocess
for raw in subprocess.check_output(["git", "ls-files", "-z", "*.blood", "*.py", "*.sh"]).split(b"\0"):
    if raw:
        path = Path(raw.decode())
        with path.open() as f:
            line = f.readline()
            if line.startswith("#!"):
                line = f.readline()
            prefix = "//" if path.suffix == ".blood" else "#"
            if line.rstrip() != prefix + " SPDX-License-Identifier: Apache-2.0":
                raise SystemExit(f"{path}: missing SPDX header")
PY
)

# Integration runs the earlier suites against the whole workspace.
first_inputs() {
    export BLOOD_TTS_LAB="$LAB" HF_HUB_OFFLINE=1
    need "$PY" "$BLOOD" "$LAB/py/venv/pyvenv.cfg" \
        "$LAB/fixtures/lexicon-149be519d9a6.tags" data/english.lex \
        tests/fixtures.lock tests/readings.tsv tests/splits.tsv tests/pronunciations.tsv tests/first-sentence.json
    for tool in "$PY" "$BLOOD"; do
        [ -x "$tool" ] || { echo "Missing executable: $tool" >&2; exit 2; }
    done
    "$PY" tools/oracle/common.py
}

product_inputs() {
    need "${BLOOD%/*}/LICENSE" "${BLOOD%/*}/UNICODE-LICENSE.txt" "${BLOOD%/*}/THIRD-PARTY-NOTICES.md" \
        /usr/bin/sandbox-exec tests/product.py tests/product_docs.py tests/get-model.sh examples/speak.blood \
        README.md THIRD-PARTY.md NOTICE LICENSE docs/ORIGIN.md docs/STREAM.md
}

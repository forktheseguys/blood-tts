# SPDX-License-Identifier: Apache-2.0
set -eu
cd "$(dirname "$0")/.."
. ./checks/common.sh
first_inputs
need docs/kernels.json docs/STREAM.md examples/speak.blood tests/session.blood tests/session.py tests/polling.py
case ${1:-} in
    lint)
        sh -n checks/session.sh
        exec sh checks/audio.sh lint ;;
    tests)
        scratch
        export BLOOD_TTS_TEST_WORK="$work" BLOOD_THREADS=8 BLOOD_NO_VERDICT_CACHE=1
        "$BLOOD" test --release --timeout=150 --show-output voice/session_tests.blood ;;
    check)
        mkdir -p "$TMPDIR" "$LAB/work/session"
        work=$(mktemp -d "$LAB/work/session/run.XXXXXXXX")
        trap 'rm -rf "$work"' EXIT
        export XDG_CACHE_HOME="$work/cache" BLOOD_THREADS=8
        BLOOD_TTS_BASE_URL="file://$MODEL" sh tools/get-model.sh "$work/model"
        "$BLOOD" build app.main -o "$work/blood-tts"
        # Compile the example and stress driver as ordinary library clients,
        # without adding a test package or files to the source workspace.
        mkdir -p "$work/src/app"
        cp -R voice "$work/src/"
        cp workspace.blood package.lock "$work/src/"
        cp examples/speak.blood tests/session.blood "$work/src/app/"
        cat > "$work/src/app/package.blood" <<'PACKAGE'
// SPDX-License-Identifier: Apache-2.0
Package {
    name: "app"
    deps: [Dep { name: "blood-tts" }]
    ffi: Ffi { symbols: ["malloc_zone_statistics"] }
}
PACKAGE
        (
            cd "$work/src"
            "$BLOOD" build app.session.main -o "$work/tests"
            "$BLOOD" build app.speak.main -o "$work/example"
        )
        # Run the operation counters in a separate build, never in the
        # executable used for timing, memory, or ordinary session tests.
        "$PY" tests/polling.py "$work"
        (cd "$work/instrumented" && "$BLOOD" build app.session.main -o "$work/proof")
        PYTHONPATH="$ROOT/tools" "$PY" -P tests/session.py "$work"
        ;;
    *) echo 'Use lint, tests or check.' >&2; exit 2 ;;
esac

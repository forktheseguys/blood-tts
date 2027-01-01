# SPDX-License-Identifier: Apache-2.0
set -eu
cd "$(dirname "$0")/.."
. ./checks/common.sh
first_inputs
if [ "${1:-}" = sound ]; then
    PYTHONPATH="$ROOT/tools" "$PY" -P tools/audio.py preflight
fi
task=first-sentence
if [ "${1:-}" = product ]; then
    task=product
    product_inputs
fi
mkdir -p "$TMPDIR" "$LAB/work/$task"
work=$(mktemp -d "$LAB/work/$task/run.XXXXXXXX")
trap 'rm -rf "$work"' EXIT
export XDG_CACHE_HOME="$work/cache" BLOOD_THREADS=8 BLOOD_NO_VERDICT_CACHE=1
export BLOOD_TTS_TEST_WORK="$work" BLOOD_TTS_LEX_RESULTS="$work/actual"

# Check both the exit code and the evidence. A removed or empty suite must
# not be counted as success. Keep each job's diagnostics together.
run() {
    log=$work/$1.log
    shift
    "$@" >"$log" 2>&1 || { status=$?; cat "$log" >&2; exit "$status"; }
    cat "$log"
}
covered() {
    grep -Fq "$2" "$work/$1.log" || { echo "Missing outcome: $3" >&2; exit 1; }
    echo "PASS $3"
}
# Pin the minimum per suite, then require Blood to run every declared case.
# A green summary for a smaller selection is not evidence for the whole suite.
total=0
suite() {
    label=$1 minimum=$2 count=0
    shift 2
    for stem do
        file=voice/${stem}_tests.blood
        need "$file"
        n=$(awk '/^test "/ {n++} END {print n+0}' "$file")
        count=$((count + n))
    done
    [ "$count" -ge "$minimum" ] || { echo "Missing outcome: $label ($count of $minimum tests)" >&2; exit 1; }
    total=$((total + count))
}
fixtures() {
    count=$(awk 'END {print NR}' "tests/$1.tsv")
    [ "$count" -ge "$2" ] || { echo "Missing outcome: $1 ($count of $2 fixtures)" >&2; exit 1; }
    echo "$count"
}
rows() {
    count=$(grep -Ec "$2" "$work/$1.log" || :)
    [ "$count" -ge "$3" ] || { echo "Missing outcome: $1 ($count of $3 rows matching $2)" >&2; exit 1; }
}
# Run independent jobs together, but always reap them before cleanup.
join() {
    status=0
    for job do wait "$job" || status=$?; done
    [ "$status" = 0 ] || exit "$status"
}

case ${1:-} in
    text)
        # One release test build includes foundation, normalize, lexicon,
        # kernels, net-text, net-sound and the real G2P/duration comparison.
        suite foundation 8 files noise plan styles tensors vocab voices
        suite kernels 9 net/reference net/conv net/lstm net/math net/norm net/team net/weights
        suite net-text 5 net/attention net/duration net/letters net/textside
        suite net-sound 5 net/sound net/source net/spectrum
        suite normalize 14 text/normal text/sentences
        suite lexicon 23 text/acronyms text/book text/forms text/lexicon text/phonemes text/stress text/tagger
        suite first-sentence 14 speech
        suite session 2 session
        suite early-sound 3 early
        readings=$(fixtures readings 1030)
        splits=$(fixtures splits 663)
        contrasts=$(fixtures pronunciations 204)
        sentences=$(fixtures phonemes 1009)
        judged=$(fixtures heteronyms 513)
        run unit "$BLOOD" test --release --show-output --timeout=150 voice & unit=$!
        run network sh checks/net-text.sh check & network=$!
        (
            run normalize sh checks/normalize.sh check
            run dictionary sh checks/lexicon.sh check
            run scan "$PY" tests/foundation.py origin "$work"
        ) & fixtures=$!
        join "$unit" "$network" "$fixtures"
        run lexical "$PY" tests/lexicon.py compare "$work"
        covered scan 'Origin:' 'O8 foundation: source privacy checks'
        covered unit "picked=$total executed=$total passed=$total failed=0 skipped=0 refused=0" \
            "foundation, kernels, normalize, lexicon, net-text, net-sound, first-sentence, session and early-sound: $total release tests"
        covered normalize "$readings reading fixtures, $splits split fixtures" 'O5 normalize: readings, splits and credits'
        covered unit "Verified $readings readings and sentence counts" 'O5 spoken readings'
        covered unit "Verified all partitions of $splits texts" 'O5 incremental splitting'
        covered dictionary 'Reproducible:' 'O5 lexicon: compiler and credits'
        covered lexical "$sentences sentences," 'O5 word-by-word KittenML comparison'
        covered unit "Judged readings: $judged/$judged" 'O5 heteronyms'
        covered unit "Pronunciation contrasts: $contrasts" 'O5 initialisms, compounds and speech in context'
        rows network '^s[0-9]+ torch ' 13
        rows network '^s[0-9]+ onnx ' 13
        covered network '36 exact BART pronunciations' 'O1 net-text: BART'
        covered network 'torch all stage bytes identical' 'O1 PyTorch text stages, durations and threads'
        covered network 'onnx all stage bytes identical' 'O1 ONNX text stages, durations and threads'
        # Pool the pauses from the eight independent full-wave tests, not their medians.
        "$PY" - "$work/unit.log" <<'PY'
import statistics
import sys

pauses = {}
with open(sys.argv[1]) as log:
    for line in log:
        if line.startswith('Opening trim: '):
            name, values = line.split(' pauses (ms):')
            pauses[name] = list(map(int, values.split()))
if len(pauses) != 8 or any(len(row) != 30 for row in pauses.values()):
    raise SystemExit('Missing outcome: 240 full-wave opening comparisons')
median = statistics.median(ms for row in pauses.values() for ms in row)
if median > 40:
    raise SystemExit(f'Median pause before clear speech: {median} ms exceeds 40 ms')
print(f'PASS O1 opening trim: 10 voices, 8 sentences, speeds 0.5, 1 and 1.6, exact cuts, median {median} ms')
PY
        covered unit "20 exact phonemes and duration vectors; $readings readings through G2P" \
            'O1/O5 first-sentence: PyTorch agreement and all readings through G2P'
        ;;
    sound)
        (
            run timing sh checks/baseline.sh tests
            run windows sh checks/baseline.sh check
        ) & baseline=$!
        (
            run oracle sh checks/oracle.sh tests
            run traces sh checks/oracle.sh check
            run kernels sh checks/kernels.sh check
        ) & reference=$!
        (
            run foundation sh checks/foundation.sh check
            BLOOD_TTS_BASE_URL="file://$MODEL" sh tools/get-model.sh "$work/local model"
            run cli "$PY" tests/first-sentence.py "$work" & cli=$!
            run audio env PYTHONPATH="$ROOT/tools" "$PY" -P tests/audio_tests.py "$work/local model" & audio=$!
            join "$cli" "$audio"
        ) & product=$!
        run sound sh checks/net-sound.sh check & network=$!
        join "$baseline" "$reference" "$product" "$network"
        rows timing '^test_.* \.\.\. ok$' 16
        rows oracle '^test_.* \.\.\. ok$' 8
        rows windows '^\| [0-9]+ \+ [0-9]+×16 \| 15 \|' 4
        rows kernels '^(48x11/d[135]|768x(2048|768)) [14] ' 10
        rows sound '^torch\.s[0-9]+\.safetensors f0=' 13
        rows sound '^onnx\.s[0-9]+\.safetensors f0=' 13
        covered timing 'OK' 'O9 baseline: timing harness and load checks'
        covered windows '128 + 12' 'O2 baseline: joined-window study'
        covered oracle 'OK' 'O1 oracle: graph, weights and fixtures'
        covered traces 'floors reproduced exactly' 'O1 oracle: ONNX and PyTorch replay'
        covered kernels 'GMAC/s' 'O3 kernels: measured rates and cost model'
        covered sound 'torch.s00' 'O1 net-sound: PyTorch stages and waveform'
        covered sound 'onnx.s00' 'O1 net-sound: ONNX stages and waveform'
        covered foundation 'Command:' 'O7 foundation: voices, version and model selection'
        covered foundation 'Download:' 'O7/O8 model installation, damage checks and credits'
        covered cli 'WAV output: existing link and null device' 'O7 output destinations'
        rows cli '^Clear speech: 10 voices × 5 sentences' 2
        covered cli 'Opening pause: 10 voices at half speed' 'O1 opening pause'
        covered cli 'D5/D8/D9:' 'O1/O7 joins, options, terminal and closed pipe'
        covered cli '24 kHz mono WAV' 'O1/O7 first-sentence: command, WAV and raw PCM'
        rows audio '^WAV [0-9]+ (cached|transcribed) ' 30
        covered audio 'WER:' 'O1 audio: 30 fresh WAVs, word error rate and levels'
        covered audio 'Unsplit long sentence:' 'O1 unsplit reading through fresh recognition'
        covered audio 'Missing word rejected: blue' 'O1 audio: missing word in a real WAV'
        ;;
    product)
        sh checks/origin.sh
        run guides "$PY" tests/product_docs.py "${BLOOD%/*}"
        covered guides "Guide: model" "O7 README, library guide and licence"
        covered guides "Origin: fourteen parts" "O8 origin record and source restrictions"
        covered guides "Notices: KittenML" "O8 credits and licence texts"
        run download sh tests/get-model.sh "$MODEL" "$work"
        covered download "Download: all seven files" "O7 model download, damage and repeat installation"
        run product "$PY" -u tests/product.py "$work" "$MODEL"
        covered product 'README: installed pinned model' 'O7 README, download, build, WAV and stdin stream'
        covered product 'README figures:' 'O7 executable size, voices and greeting'
        covered product 'Automatic preparation:' 'O7 both installation orders'
        covered product 'Built and ran example: examples/speak.blood' 'O7 library example and session'
        covered product 'Automatic clauses:' 'O7 automatic long readings and opt-out'
        covered product 'D9: model selection' 'O7 help, version, voices and speed errors'
        covered product 'D9: single-bit damage' 'O7 damaged and incomplete models'
        covered product 'D9: empty input' 'O7 empty input, output errors, terminal and closed pipe'
        covered product 'Offline: sandbox-exec' 'O7 network denied'
        ;;
    *) echo 'Use text, sound or product.' >&2; exit 2 ;;
esac

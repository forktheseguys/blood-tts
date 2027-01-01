# SPDX-License-Identifier: Apache-2.0
set -eu
export LC_ALL=C.UTF-8
export BLOOD_TTS_LAB=${BLOOD_TTS_LAB:-$HOME/Projects/blood-tts-lab}
case $BLOOD_TTS_LAB in /*) ;; *) BLOOD_TTS_LAB=$PWD/$BLOOD_TTS_LAB ;; esac
cd "$(dirname "$0")/.."
lab=$BLOOD_TTS_LAB
py=$lab/py/venv/bin/python
missing() { echo "Missing LAB file: $1" >&2; exit 2; }
need() { for f do [ -f "$f" ] && [ -r "$f" ] || missing "$f"; done; }
need "$py" "$lab/py/venv/pyvenv.cfg"
[ -x "$py" ] || missing "$py"
export HF_HOME="$lab/caches/hf" HF_HUB_OFFLINE=1 PYTHONNOUSERSITE=1
export XDG_CACHE_HOME=${XDG_CACHE_HOME:-$PWD/.blood-cache} TMPDIR=${TMPDIR:-$PWD/.blood-cache/tmp}
mkdir -p "$XDG_CACHE_HOME" "$TMPDIR"
case ${1:-} in
  lint)
    sh -n checks/baseline.sh
    set -- tools/measure.py tools/calibrate.py tools/early_sound.py tests/measure_tests.py tests/fake_program.py
    "$py" -m py_compile "$@"
    for f in "$@" checks/baseline.sh; do
      head -1 "$f" | grep -qx '# SPDX-License-Identifier: Apache-2.0' || exit 1
    done
    ;;
  tests|check)
    model=$lab/model/kitten
    kit=$lab/sources/KittenTTS/kittenml
    tiny=$kit/kittentts2_tiny
    need "$model/config.json" "$model/vocab.json" "$model/voices_en.npz" \
      "$model/kitten_tts_2_nano_en.safetensors" "$model/g2p/cmu_misaki_us.json" \
      "$model/g2p/g2p_bart_en_us/config.json" "$model/g2p/g2p_bart_en_us/model.safetensors"
    need "$kit/__init__.py" "$kit/preprocess.py" "$kit/repo.py" "$tiny/__init__.py" "$tiny/model.py" \
      "$tiny/torch_model.py" "$tiny/frontend/__init__.py" "$tiny/frontend/english.py" \
      "$tiny/frontend/phonemize_v1.py" "$tiny/frontend/tts_norm.py" "$tiny/networks/__init__.py" \
      "$tiny/networks/modules.py" "$tiny/networks/istftnet_mini_2.py" "$tiny/networks/custom_stft.py"
    site=$lab/py/venv/lib/$("$py" -c 'import sys; print("python%d.%d" % sys.version_info[:2])')/site-packages
    for pkg in torch numpy safetensors transformers huggingface_hub misaki spacy en_core_web_sm num2words; do
      need "$site/$pkg/__init__.py"
    done
    need "$site/misaki/en.py" "$site/misaki/data/us_gold.json" "$site/misaki/data/us_silver.json" \
      "$site/en_core_web_sm/meta.json" "$site/safetensors/torch.py"
    # spaCy can silently default missing state or fail later without a filename.
    # Check the data used by the installed version, not just its Python package.
    pkg=$site/en_core_web_sm
    version=$("$py" -c 'import json, sys; print(json.load(open(sys.argv[1]))["version"])' "$pkg/meta.json")
    data=$pkg/en_core_web_sm-$version
    need "$data/config.cfg" "$data/meta.json" "$data/tokenizer" "$data/attribute_ruler/patterns" \
      "$data/lemmatizer/lookups/lookups.bin" "$data/ner/moves" "$data/parser/moves"
    for component in tok2vec tagger parser ner senter; do
      need "$data/$component/cfg" "$data/$component/model"
    done
    for part in key2row lookups.bin strings.json vectors vectors.cfg; do
      need "$data/vocab/$part"
    done
    need "$site/en_core_web_sm-$version.dist-info/METADATA"
    if [ "$1" = tests ]; then
      exec "$py" tests/measure_tests.py
    fi
    export PYTHONPATH="$lab/sources/KittenTTS"
    exec "$py" tools/early_sound.py --check
    ;;
  *) echo 'usage: sh checks/baseline.sh lint|tests|check' >&2; exit 2 ;;
esac

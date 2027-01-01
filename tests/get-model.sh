# SPDX-License-Identifier: Apache-2.0
set -eu
source_dir=$1
tmp=$2
dest="$tmp/local model"
mkdir -p "$tmp/repo/tools" "$tmp/repo/data"
cp tools/get-model.sh "$tmp/repo/tools/"
script=$tmp/repo/tools/get-model.sh
grep -q 0843ae614780b04e4260c91b601e374c4b81250d "$script"

# The dictionary is part of every complete install, even offline.
if BLOOD_TTS_BASE_URL="file://$source_dir" sh "$script" "$dest" 2>"$tmp/error"; then
    echo "Installed a model without the lexicon." >&2; exit 1
fi
grep -q 'english.lex' "$tmp/error"
test ! -e "$dest"
cp data/english.lex "$tmp/repo/data/"

# A one-byte change in transit must never become the installed config.
mkdir "$tmp/changed"
ln -s "$source_dir/kitten_tts_2_nano_en.safetensors" "$tmp/changed/"
ln -s "$source_dir/voices_en.npz" "$tmp/changed/"
{ printf X; tail -c +2 "$source_dir/config.json"; } >"$tmp/changed/config.json"
if BLOOD_TTS_BASE_URL="file://$tmp/changed" sh "$script" "$dest" 2>"$tmp/error"; then
    echo "Accepted a damaged download." >&2; exit 1
fi
grep -q 'SHA-256.*config.json' "$tmp/error"
test ! -e "$dest/config.json"
test -z "$(find "$dest" -name '*.part.*' -print)"

# Transfer failure, rather than a completed transfer with a bad digest.
mv "$tmp/changed/config.json" "$tmp/damaged"
if BLOOD_TTS_BASE_URL="file://$tmp/changed" sh "$script" "$dest" 2>"$tmp/error"; then
    echo "Accepted a missing source file." >&2; exit 1
fi
test ! -e "$dest/config.json"
test -z "$(find "$dest" -name '*.part.*' -print)"

BLOOD_TTS_BASE_URL="file://$source_dir" sh "$script" "$dest"
for file in kitten_tts_2_nano_en.safetensors voices_en.npz config.json vocab.json \
    g2p/cmu_misaki_us.json g2p/g2p_bart_en_us/config.json g2p/g2p_bart_en_us/model.safetensors
do
    cmp "$dest/$file" "$source_dir/$file"
done
cmp "$dest/english.lex" data/english.lex
test ! -e "$dest/speech.pack"

# The second run must use no source at all, but still install our lexicon.
printf 'word\twɜrd\n' >"$tmp/repo/data/english.lex"
BLOOD_TTS_BASE_URL="file://$tmp/absent" sh "$script" "$dest"
cmp "$dest/english.lex" "$tmp/repo/data/english.lex"
# Older programs can print help but reject --prepare with a usage error.
mkdir "$tmp/repo/out"
cat >"$tmp/repo/out/blood-tts" <<'OLD'
#!/bin/sh
if [ "$1" = --help ]; then echo 'Usage: blood-tts [text]'; exit 0; fi
exit 2
OLD
chmod +x "$tmp/repo/out/blood-tts"
BLOOD_TTS_BASE_URL="file://$tmp/absent" sh "$script" "$dest"
test ! -e "$dest/speech.pack"
BLOOD_TTS_BASE_URL="file://$tmp/absent" sh tools/get-model.sh "$dest"
cmp "$dest/english.lex" data/english.lex

cp "$tmp/damaged" "$dest/config.json"
if BLOOD_TTS_BASE_URL="file://$source_dir" sh "$script" "$dest" 2>"$tmp/error"; then
    echo "Accepted a damaged existing file." >&2; exit 1
fi
grep -q 'SHA-256.*config.json' "$tmp/error"
cmp "$dest/config.json" "$tmp/damaged"
echo "Download: all seven files, damage, offline rerun and lexicon checked"

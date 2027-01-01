# SPDX-License-Identifier: Apache-2.0
# Usage: sh tools/get-model.sh [FOLDER]
set -eu
[ "$#" -le 1 ] || { echo "Use get-model.sh [FOLDER]." >&2; exit 2; }
folder=${1:-models/kitten}
revision=0843ae614780b04e4260c91b601e374c4b81250d
base=${BLOOD_TTS_BASE_URL:-https://huggingface.co/KittenML/kitten-tts-2-nano/resolve/$revision}
root=$(dirname "$0")/..
lex=$root/data/english.lex
[ -s "$lex" ] || { echo "Missing required lexicon: $lex" >&2; exit 1; }
part=
trap 'if [ -n "$part" ]; then rm -f "$part"; fi' EXIT
trap 'exit 1' HUP INT TERM

verify() {
    sum=$(shasum -a 256 < "$1")
    if [ "${sum%% *}" != "$2" ]; then
        echo "SHA-256 mismatch for $3; remove the damaged file before trying again." >&2
        exit 1
    fi
}

mkdir -p "$folder/g2p/g2p_bart_en_us"
while read -r hash file; do
    dest=$folder/$file
    if [ -e "$dest" ]; then
        verify "$dest" "$hash" "$file"
        continue
    fi
    part=$(mktemp "$dest.part.XXXXXXXX")
    case $base in
        file://*) cp "${base#file://}/$file" "$part" ;;
        /*) cp "$base/$file" "$part" ;;
        *) curl -q --fail --silent --show-error --location --proto '=https' \
              --output "$part" "$base/$file" ;;
    esac
    verify "$part" "$hash" "$file"
    mv "$part" "$dest"
    part=
done <<'FILES'
fbc62944a26767ac019fddd5cd1eda54005c6c5c1ab6e6cd7ece61b567d8c0a7  kitten_tts_2_nano_en.safetensors
8dd673489b0130f23dd32d8c8b7cd49cf454cad029eaa6f0cd8c0f386c374e3e  voices_en.npz
165db76ea801f743b41ab922bdb50d0fcd40ea2b03db1dd0c9c3ce240cf73db7  config.json
f96ba7baac25095152c28d9d23bca33685cd7411aad802f9fb1c9a3d2b06d046  vocab.json
ae564e1a76df3501058a5ec99d135d016759c9475042fb6c3811374daee1ef04  g2p/cmu_misaki_us.json
8deb3537fb29c63cd9f20d75515ae06e4c92f1b6db0703a2d45bca95b33a53a4  g2p/g2p_bart_en_us/config.json
dc4a02e62d4fcb4bb4097ecf00db89b8e1a12a549a52ab6adfbba220b80a55c5  g2p/g2p_bart_en_us/model.safetensors
FILES

part=$(mktemp "$folder/english.lex.part.XXXXXXXX")
cp "$lex" "$part"
mv "$part" "$folder/english.lex"
part=

program=$root/out/blood-tts
if [ -x "$program" ] && "$program" --help 2>/dev/null | grep -q '^--prepare[[:space:]]'; then
    "$program" --model "$folder" --prepare
fi

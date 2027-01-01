# SPDX-License-Identifier: Apache-2.0
"""Build the sorted English dictionary. See voice/text/book.blood for the reader."""
from collections import Counter, defaultdict
import random
import hashlib
import json
import os
from pathlib import Path
import struct
import sys
import zlib
from importlib.resources import files

LAB = Path(os.environ.get('BLOOD_TTS_LAB') or Path.home() / 'Projects/blood-tts-lab')
MODEL = LAB / 'model/kitten'
BLOCK = 512
TAGS = ['DEFAULT', 'None', 'NOUN', 'VERB', 'ADJ', 'ADV', 'DT', 'VBD', 'VBN', 'VBP']
# A one-byte alphabet makes prefix comparisons cheap, even for IPA.
PHONES = 'AIOTWYbdfhijklmnpstuvwzæðŋɑɔəɛɜɡɪɹʃʊʌʒʤʧˈˌθᵊᵻ'


# The last two distinctions (past vs participle, adjective vs adverb)
# matter for used to and nearby. Keep the classes shared across spellings.
NOUN, VB, VBZ, VBD, VBN, ADJ, ADV, DT, CONJ, PREP, RP, OTHER = range(12)
SIZE = 16384
CLASSES = 12
LABELS = LAB / 'fixtures/lexicon-149be519d9a6.tags'
SHA = {
    LABELS.name: '149be519d9a60405bdb0d56655d6c65f9fc0fe3dd4d2122dbcf012828e3026ee',
    'us_gold.json': 'dc414872a49a28ae6c141463d502fd945f3b2fde040484fdc47d00cc4612686f',
    'us_silver.json': 'de8f67be911bb6c659187b4a65fd966b6a30e56350e0f790d763210b053ac475',
    'cmu_misaki_us.json': 'ae564e1a76df3501058a5ec99d135d016759c9475042fb6c3811374daee1ef04',
    'vocab.json': 'f96ba7baac25095152c28d9d23bca33685cd7411aad802f9fb1c9a3d2b06d046',
}


def coarse(word, tag):
    if word == 'that': return DT if tag == 'DT' else CONJ
    if word == 'in': return RP if tag in ('RP', 'RB') else PREP
    if tag.startswith('NN'): return NOUN
    if tag.startswith('JJ'): return ADJ
    if tag.startswith('RB'): return ADV
    if tag == 'VBP' and word in ('read', 'reread', 'wound'): return VBD
    return {'VB': VB, 'VBP': VB, 'VBZ': VBZ, 'VBD': VBD, 'VBN': VBN,
            'DT': DT, 'CC': CONJ, 'WDT': CONJ, 'IN': PREP, 'TO': PREP,
            'RP': RP}.get(tag, OTHER)


def code(raw):
    h = 1
    for b in raw:
        h = (h * 257 + b) % 1000000007
    return h


def bucket(i, h):
    x = (h + 7919 * i) * 2654435761
    return (x >> 18) % SIZE


def features(window, priors):
    # Same 5-token stencil as voice/text/tagger.blood. A frequent word's
    # most likely coarse class lets near-synonyms share context evidence.
    values, kinds = [], []
    for w in window:
        b = w.encode()
        h = code(b)
        prior = priors[bucket(0, h)]
        kind = prior % 16 if prior // 16 == h % 16 else 0
        kinds.append(kind)
        values.extend((h, code(b[-3:]), code(b[-1:]), kind))
    a, b, _, c, d = kinds
    values.extend((a*16+b, b*16+c, c*16+d, b*256+c*16+d,
                   values[8]*16+b, values[8]*16+c, values[4]*16+c, values[12]*16+b))
    # Adjacent word pairs give e.g. a phrasal verb its own evidence,
    # independent of other uses of the same preposition.
    values.extend((values[8]*65537+values[4], values[8]*65537+values[12],
                   values[8]*65537+values[0], values[8]*65537+values[16]))
    return [bucket(i+1, h) for i, h in enumerate(values)]


def samples(labels, targets, rng):
    sentences = labels.splitlines()
    rng.shuffle(sentences)
    # The published regressions are development material, not validation.
    # Hold out a full tenth of the total from the other two sources.
    reserve = round(len(sentences) / 10)
    counts = defaultdict(Counter)
    examples = ([], [])
    for row in sentences:
        origin, line = row.split('\t')
        held = origin != 'project' and reserve > 0
        if held: reserve -= 1
        pairs = []
        for token in line.split():
            w, tag = token.rsplit('/', 1)
            w = w.lower()
            if pairs and (w.startswith("'") or w == "n't"):
                root, pos = pairs.pop()
                w, tag = root + w, pos
            pairs.append((w, tag))
        words = ['^', '^'] + [w for w, _ in pairs] + ['$', '$']
        for i, (w, tag) in enumerate(pairs):
            label = coarse(w, tag)
            if not held: counts[w][label] += 1
            if w in targets:
                examples[held].append((words[i:i+5], label))
    # Four bits of fingerprint, four of class. Keep the most frequent in
    # each bucket; no spellings or example sentences go into the model.
    priors = bytearray(SIZE)
    for w in sorted(counts, key=lambda w: sum(counts[w].values())):
        if sum(counts[w].values()) < 3: continue
        h = code(w.encode())
        priors[bucket(0, h)] = 16 * (h % 16) + counts[w].most_common(1)[0][0] + 1
    return priors, *examples


def predict(weights, fs):
    scores = [sum(col) for col in zip(*(weights[f] for f in fs))]
    return max(range(CLASSES), key=scores.__getitem__)


def train(labels, targets):
    rng = random.Random(421)
    priors, train_rows, held = samples(labels, targets, rng)
    examples = [(features(window, priors), y) for window, y in train_rows]
    weights = [[0] * CLASSES for _ in range(SIZE)]
    totals = [[0] * CLASSES for _ in range(SIZE)]
    # Each update contributes to the sum of all subsequent weight vectors.
    remaining = steps = len(examples) * 8
    for _ in range(8):
        rng.shuffle(examples)
        for fs, y in examples:
            predicted = predict(weights, fs)
            if predicted != y:
                for f in fs:
                    weights[f][y] += 1
                    weights[f][predicted] -= 1
                    totals[f][y] += remaining
                    totals[f][predicted] -= remaining
            remaining -= 1
    # Biased int8: adding the same offset to every class preserves argmax.
    weights = [bytes(max(0, min(255, 128 + round(5 * v / steps))) for v in row) for row in totals]
    scores = defaultdict(Counter)
    for window, y in held:
        word = 'used to' if window[2:4] == ['used', 'to'] else window[2]
        scores[word][predict(weights, features(window, priors)) == y] += 1
    print('Holdout (matching tags / total):', ' '.join(f'{w}:{s[True]}/{s.total()}' for w, s in sorted(scores.items())))
    model = bytes(priors) + b''.join(weights)
    assert len(model) <= 250_000
    return zlib.compress(model, 9, wbits=-15)


def checked(path):
    if not path.is_file():
        print(f'Missing required file: {path}', file=sys.stderr)
        raise SystemExit(2)
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA[path.name]:
        raise ValueError(f'Unexpected SHA-256: {path}')
    return raw.decode('utf8')


def read(path):
    return json.loads(checked(path))


def entries(us):
    cmu = read(MODEL / 'g2p/cmu_misaki_us.json')
    assert not set(PHONES) - read(MODEL / 'vocab.json').keys()
    # Accented spellings reach KittenML's CMU fallback *after* folding,
    # unlike plain English. Retain the alternate only where lists disagree.
    alternates = {'~' + k: v for k, v in cmu.items() if k in us and us[k] != v}
    for word, value in sorted((cmu | us | alternates).items()):
        # Skip only supplemental forms for which the US stem and the
        # runtime -s rule already give the identical CMU pronunciation.
        if word not in us and len(word) > 2 and word.endswith('s') and not word.endswith('ss'):
            stem = us.get(word[:-2] if word.endswith("'s") else word[:-1])
            if isinstance(stem, str) and stem:
                tail = 's' if stem[-1] in 'ptkfθ' else 'ᵻz' if stem[-1] in 'szʃʒʧʤ' else 'z'
                if stem + tail == value: continue
        variants = value if isinstance(value, dict) else {'DEFAULT': value}
        encoded = bytearray()
        for tag, phones in sorted(variants.items(), key=lambda item: TAGS.index(item[0])):
            if tag != 'DEFAULT':
                encoded.append(TAGS.index(tag))
            sounds = (phones or '').replace('ɾ', 'T').replace('ʔ', 't')
            encoded.extend(PHONES.index(c) + 10 for c in sounds)
        yield word.encode('ascii'), bytes(encoded), word not in us


def block(rows):
    last_key = last_value = b''
    raw = bytearray()
    for key, value, fallback in rows:
        k = len(os.path.commonprefix((last_key, key)))
        v = len(os.path.commonprefix((last_value, value)))
        assert k < 128
        raw.extend((k + 128 * fallback, len(key) - k, v, len(value) - v))
        raw.extend(key[k:])
        raw.extend(value[v:])
        last_key, last_value = key, value
    assert len(raw) < 65536
    return bytes([len(rows[0][0])]) + rows[0][0] + zlib.compress(raw, 9, wbits=-15)


def build():
    data = files('misaki.data')
    us = read(data / 'us_silver.json') | read(data / 'us_gold.json')
    targets = {w for w, v in us.items() if isinstance(v, dict) and 'None' not in v and w.islower()}
    model = train(checked(LABELS), targets | {'in'})
    print(len(model), 'compressed tagger bytes')
    rows = list(entries(us))
    pages = [block(rows[i:i + BLOCK]) for i in range(0, len(rows), BLOCK)]
    index = [4 * (len(pages) + 2)]
    for page in pages:
        index.append(index[-1] + len(page))
    result = struct.pack(f'<{len(index) + 1}I', len(pages), *index) + b''.join(pages) + model
    if len(result) > 2_000_000:
        raise ValueError('dictionary exceeds 2 MB')
    print(len(rows), 'entries;', len(result), 'bytes;', hashlib.sha256(result).hexdigest())
    return result


if __name__ == '__main__':
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / 'data/english.lex'
    blob = build()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(blob)

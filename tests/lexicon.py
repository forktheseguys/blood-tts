# SPDX-License-Identifier: Apache-2.0
"""Exercise the dictionary compiler against the checked-in model asset."""
import hashlib
import json
import os
import re
from pathlib import Path
import subprocess
import sys


def dictionary(temp):
    stored = Path('data/english.lex')
    assert stored.is_file() and 0 < stored.stat().st_size <= 2_000_000, 'missing or oversized dictionary'
    for i in range(2):
        target = temp / f'english{i}.lex'
        subprocess.run([sys.executable, 'tools/lexicon.py', target], check=True)
        assert target.read_bytes() == stored.read_bytes(), 'not a byte-identical build'
    print('Reproducible:', stored.stat().st_size, hashlib.sha256(stored.read_bytes()).hexdigest())


def compare(temp):
    lab = Path(os.environ.get('BLOOD_TTS_LAB') or Path.home() / 'Projects/blood-tts-lab')
    vocab = set(json.loads((lab / 'model/kitten/vocab.json').read_text()))
    corpus = Path('tests/corpus.txt').read_text().splitlines()
    # Pin the stored KittenML output independently of the implementation.
    oracle = Path('tests/phonemes.tsv').read_bytes()
    assert hashlib.sha256(oracle).hexdigest() == 'c6b4df16b18bd4e0c28e2b6f03411175911a29cebef09229a724288f175ce954'
    reference = oracle.decode('utf8').splitlines()
    actual = (temp / 'actual').read_text().splitlines()
    assert len(set(corpus)) == len(corpus) >= 300
    docs = Path('docs/PHONEMES.md').read_text()
    # One row per mismatch: sentence, position, spelling, oracle, ours, verdict.
    notes = {}
    for line in docs.splitlines():
        if re.match(r'^\|\s*\d+\s*\|', line):
            number, index, word, expected, got, verdict, reason = map(str.strip, line.strip('|').split('|'))
            assert verdict in ('better', 'equal', 'worse') and reason
            key = int(number), int(index), word, expected, got
            assert key not in notes
            notes[key] = verdict
    total = differences = worse = 0
    for n, (input_text, row, result) in enumerate(zip(corpus, reference, actual, strict=True), 1):
        sentence, phones = row.split('\t')
        assert input_text == sentence and sentence.strip()
        assert not (set(phones + result) - vocab), (n, set(phones + result) - vocab)
        for i, (word, want, got) in enumerate(zip(sentence.split(), phones.split(), result.split(), strict=True), 1):
            total += 1
            if want != got:
                differences += 1
                key = n, i, word, want, got
                assert key in notes, ('unjudged', key)
                worse += notes.pop(key) == 'worse'
    assert not notes, ('stale judgements', notes)
    print(f'{len(corpus)} sentences, {total} words, {differences} differences, {worse} worse')
    assert differences * 100 <= total * 2 and worse * 100 < total
    cases = Path('tests/heteronyms.tsv').read_text().splitlines()
    assert len(set(cases)) == len(cases) >= 60
    readings = {}
    for case in cases:
        text, word, expected = case.split('\t')
        assert word in text.lower() and expected and not set(expected) - vocab
        readings.setdefault(word, set()).add(expected)
    assert all(len(options) >= 2 for options in readings.values())
    assert set('read live lead wind tear close use record present object'.split()) <= readings.keys()


if __name__ == '__main__':
    mode, directory = sys.argv[1:]
    if mode == 'compare':
        compare(Path(directory))
    else:
        assert mode == 'dictionary'
        dictionary(Path(directory))
        notice = Path('docs/ORIGIN.md').read_text().split('\n## English dictionary and phonemizer\n')[1].split('\n## ', 1)[0]
        for credit in ('misaki', 'Apache-2.0', 'KittenML', 'CMUdict', 'Carnegie Mellon University'):
            assert credit in notice, f'Missing credit: {credit}'

# SPDX-License-Identifier: Apache-2.0
"""Check attribution, licence texts, user-facing links and README images."""
import hashlib
from pathlib import Path
import re
import sys


def require(text, *pieces):
    for piece in pieces:
        assert piece in text, f'Missing {piece[:80]!r}'


def section(text, title):
    header = f'\n## {title}\n'
    require(text, header)
    return text.split(header, 1)[1].split('\n## ', 1)[0]


def guide():
    readme = Path('README.md').read_text()
    for link in re.findall(r'\b(?:src|srcset|href)="([^"]+)"', readme):
        if link.startswith('#'):
            require(readme, f'id="{link[1:]}"')
        elif '://' not in link:
            assert Path(link).is_file(), link
    # Picture headings use their alt text as the section title.
    readme = re.sub(r'<h2[^>]*>\s*<picture>\s*<source [^>]+>\s*'
                    r'<img [^>]*alt="([^"]+)"[^>]*>\s*</picture>\s*</h2>', r'## \1', readme)
    plain = re.sub(r'<[^>]+>', '', readme)
    intro = re.sub(r'\[([^]]+)\]\([^)]+\)', r'\1', plain.split('\n## ', 1)[0])
    require(' '.join(intro.split()), 'KittenML made the model, Kitten TTS 2 Nano', 'Blood', 'Apple silicon')
    require(readme, '24 kHz', '16-bit')
    for title in ('Ten voices', 'Get the model',
                  'Use it', 'In your app', 'Licence'):
        assert section(plain, title).strip(), title
    assert not re.search(r'\b(faster|first ever|the (?:first|only) (?:engine|program|implementation))\b', readme, re.I)
    require(section(readme, 'In your app'), 'examples/speak.blood', 'docs/STREAM.md')
    require(Path('docs/STREAM.md').read_text(), 'voice.Speech.open', 'voice.Session.new', 'session.start',
            'session.feed', 'session.finish', 'session.pull', 'session.cancel', 'session.close')
    for path in map(Path, ('README.md', 'docs/ORIGIN.md', 'docs/STREAM.md', 'THIRD-PARTY.md')):
        for link in re.findall(r'\]\(([^)#]+)', path.read_text()):
            if '://' not in link:
                assert (path.parent / link).exists(), (path, link)
    print('Guide: model, command, library, limitations, links and licence')


def origins():
    text = Path('docs/ORIGIN.md').read_text()
    assert not list(Path('docs/origin').glob('*.md')), 'Unmerged origin notes'
    for title, source in {
        'Foundation': 'voices_en.npz', 'Baseline': 'istftnet_mini_2.py', 'Oracle': 'torch_model.py',
        'Kernels': 'Blood', 'Normalization': 'tts_norm.py', 'English dictionary and phonemizer': 'CMUdict',
        'Text networks': 'Fallback._bart', 'Sound network': 'KittenML', 'First sentence': '_chunk',
        'Audio regression tests': 'kitten-asr-tiny', 'Session': 'PoolTasks', 'Early sound': 'joined-window',
        'Speed': 'Blood', 'Product': 'KittenML',
    }.items():
        require(section(text, title), source)
    print('Origin: fourteen parts and their sources recorded')


def licences(toolchain):
    text = Path('THIRD-PARTY.md').read_text()
    require(Path('NOTICE').read_text(), 'Copyright 2026 The blood-tts authors')
    require(section(text, 'KittenML'), 'Kitten TTS 2 Nano', 'KittenTTS', 'tts_norm.py', 'Apache-2.0')
    require(section(text, 'misaki'), 'hexgrad', 'us_gold.json', 'us_silver.json', 'english.lex', 'Apache-2.0')
    cmu = section(text, 'CMUdict')
    require(cmu, 'KittenML', 'g2p/cmu_misaki_us.json', 'Carnegie Mellon University')
    # LICENSE next to cmudict.dict in cmudict 1.1.3, independent of line wrapping.
    notice = cmu.split('```text', 1)[1].split('```', 1)[0]
    digest = hashlib.sha256(' '.join(notice.split()).encode()).hexdigest()
    assert digest == '7bfabdd5ef01151c99c3a0f6c626c8292cb635c26d955a886b4431f9dd8f6771', 'CMUdict licence text'
    require(section(text, 'Blood 0.0.23'), "Blood's standard library", (toolchain / 'LICENSE').read_text().strip())
    require(text, Path('LICENSE').read_text().strip(),
            (toolchain / 'UNICODE-LICENSE.txt').read_text().strip(), 'Copyright (c) 2025 Victor Zverovich',
            'Copyright 2020-2025 Junekey Jeon', 'Copyright 2016 Eric Biggers', 'Copyright 2024 Google LLC')
    upstream = (toolchain / 'THIRD-PARTY-NOTICES.md').read_text()
    for title in ('FDLIBM — LicenseRef-FDLIBM', 'LLVM Exceptions to the Apache 2.0 License', 'BSD License (Zstandard)'):
        require(text, section(upstream, title).strip())
    print('Notices: KittenML rules and model, misaki, CMUdict, Blood and their licence texts')


if __name__ == '__main__':
    guide()
    origins()
    licences(Path(sys.argv[1]))

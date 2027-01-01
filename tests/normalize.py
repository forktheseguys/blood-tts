# SPDX-License-Identifier: Apache-2.0
"""Check the public reading contract independently of Blood's TSV loader."""
from pathlib import Path
import re


def require(condition, message):
    if not condition:
        raise SystemExit(message)


# The specified examples must not disappear as we extend the fixture set.
examples = '''It cost $5.99.
$24.5B
€20
£3.50
at 3:45pm on 2026-10-13
10:00
07:05
9am
7/4/2026
the 1990s
in 1905
1,234 books
5km
1 km
-3°C
50%
3/4 cup
2nd
10-15
Dr. Smith lives on St. Paul St.
J. R. R. Tolkien wrote it. I read it.
The U.S. economy grew.
Henry VIII
World War II
Chapter IV
Call (555) 123-4567.
v2.0.1
Q3 2025
e.g. apples
etc.
https://example.com/a?b=1
a@b.com
Hi 👋🏽 there
👋'''.splitlines() + ['', '   ']

cases = set()
for row in Path('tests/readings.tsv').read_text().splitlines():
    source, expected, sentences = row.split('\t')
    require(re.fullmatch(r'''[a-zA-Z ',.!?;:—…"()-]*''', expected), f'D4: {row}')
    require(expected == expected.strip() and '  ' not in expected, f'Spacing: {row}')
    require(int(sentences) >= 0 and bool(int(sentences)) == bool(expected), f'Count: {row}')
    cases.add(source)
require(len(cases) >= 200, 'Need at least 200 distinct reading cases')
require(not set(examples) - cases, f'Missing readings: {sorted(set(examples) - cases)}')
splits = set(Path('tests/splits.tsv').read_text().splitlines())
require(len(splits) >= 40 and all(s.strip() for s in splits), 'Need 40 distinct nonempty split cases')
for name in ('docs/READING.md', 'docs/ORIGIN.md'):
    text = Path(name).read_text()
    if name == 'docs/ORIGIN.md':
        text = text.split('\n## Normalization\n')[1].split('\n## ', 1)[0]
    for credit in ('KittenML', 'tts_norm.py', 'Apache-2.0'):
        require(credit in text, f'Missing {credit} credit in {name}')
print(f'Validated {len(cases)} reading fixtures, {len(splits)} split fixtures and KittenML credits.')

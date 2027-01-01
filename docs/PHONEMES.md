# English phonemes

`voice.text.Lexicon.open(path)` reads the installed `english.lex` once.
`lex.phonemes(normalized, guess)` takes D4 words and a `str -> str` function
for unknown spellings. Feed its result to `voice.Vocab.ids`. The lexicon does not run the neural
word guesser itself. It uses a small averaged perceptron to select dictionary
variants. A local window cannot resolve arbitrary syntax or infer intent.

## Comparison

`tests/corpus.txt` contains 1,009 normalized sentences prepared for this project,
including the review regressions. To refresh the oracle intentionally, run
`python tools/phonemes.py` in the LAB environment. It calls KittenML's
`EnglishG2P` with `normalise=False`. The two columns of `tests/phonemes.tsv`
are exactly that input and the resulting phonemes. Checks read the stored
text; no oracle or network is needed. Each whitespace word counts once,
including its punctuation, casing effects and stress. The stand-in returns
`?` for an unknown word, not the oracle's answer.

`tests/heteronyms.tsv` stores hand judgements: sentence, one target word
and expected pronunciation in context. The test compares the target's
whitespace position, not whether the sound occurs somewhere in the sentence.

## Differences

| Sentence | Word # | Spelling | KittenML | Blood | Verdict | Reason |
|---|---|---|---|---|---|---|
| 452 | 2 | read | ɹˈɛd | ɹˈid | equal | Repeated bedtime habit; present tense. |
| 455 | 4 | read | ɹˈid | ɹˈɛd | better | Past participle after have. |
| 462 | 3 | read | ɹˈɛd | ɹˈid | equal | A general habit, not a past account. |
| 469 | 2 | read | ɹˈɛd | ɹˈid | equal | Every day signals a current routine. |
| 511 | 4 | lead. | lˈid. | lˈɛd. | better | Paint contains the metal. |
| 512 | 6 | lead. | lˈid. | lˈɛd. | better | Water was tested for the metal. |
| 513 | 6 | lead. | lˈid. | lˈɛd. | better | The pipes are made of metal. |
| 514 | 1 | Lead | lˈid | lˈɛd | better | The paint contains metal. |
| 515 | 2 | lead | lˈid | lˈɛd | better | The core of a pencil, not a head start. |
| 516 | 1 | Lead | lˈid | lˈɛd | better | The sentence defines a metal. |
| 517 | 5 | lead | lˈid | lˈɛd | better | Radiation shielding material. |
| 518 | 7 | lead. | lˈid. | lˈɛd. | better | Metal in the pipes. |
| 541 | 3 | tear | tˈɪɹ | tˈɛɹ | better | A rip in cloth. |
| 542 | 4 | tear | tˈɪɹ | tˈɛɹ | better | A rip in denim. |
| 550 | 3 | close | klˈOs | klˈOz | better | The stores stop serving customers. |
| 551 | 6 | close? | klˈOs? | klˈOz? | better | The verb for ceasing business. |
| 585 | 3 | used | jˈuzd | jˈust | better | Accustomed to, with a voiceless ending. |
| 587 | 4 | record | ɹˈɛkəɹd | ɹəkˈɔɹd | better | The phone captures video; verb. |
| 643 | 4 | refuse | ɹəfjˈuz | ɹˈɛfjˌus | better | The truck collects garbage; noun. |
| 648 | 3 | content | kˈɑntɛnt | kəntˈɛnt | better | Satisfied; adjective. |
| 653 | 4 | bass? | bˈæs? | bˈAs? | better | Playing the instrument, not catching fish. |
| 654 | 5 | bass | bˈæs | bˈAs | better | Low register of the guitar. |
| 657 | 6 | bass | bˈæs | bˈAs | better | Low register of a voice. |
| 660 | 4 | minute | mˈɪnət | mInˈut | better | Very small; not a unit of time. |
| 661 | 2 | minute | mˈɪnət | mInˈut | better | Extremely small; adjective. |
| 676 | 5 | bow. | bˈO. | bˈW. | better | Bending at the waist. |
| 678 | 4 | bow. | bˈO. | bˈW. | better | Acknowledging applause. |
| 679 | 5 | bow | bˈO | bˈW | better | The front of a vessel. |
| 687 | 2 | contract | kˈɑntɹˌækt | kəntɹˈækt | better | The muscles shorten; verb. |
| 710 | 3 | houses | hˈWsᵻz | hˈWzᵻz | better | Provides shelter; verb. |
| 714 | 3 | conflict. | kˈɑnflˌɪkt. | kənflˈɪkt. | better | The schedules clash; verb. |
| 724 | 4 | learned | lˈɜɹnd | lˈɜɹnɪd | better | Scholarly; two syllables. |
| 735 | 6 | brûlée. | bɹulˈi. | bɹˈuli. | worse | The dessert usually takes final stress; the folded headword loses it. |
| 821 | 6 | A. | ˈA | ˈA. | equal | The letter sounds the same; Blood retains the sentence stop. |
| 881 | 6 | lead. | lˈid. | lˈɛd. | better | Traces of metal in the sample. |
| 889 | 4 | tear | tˈɪɹ | tˈɛɹ | better | A rip in fabric. |
| 913 | 6 | read | ɹˈid | ɹˈɛd | better | She opened the letter; the coordinated action is also past. |
| 953 | 5 | read | ɹˈid | ɹˈɛd | better | Past account after sat down. |
| 955 | 3 | close | klˈOs | klˈOz | better | The schools stop holding classes for the summer. |
| 1006 | 2 | read | ɹˈɛd | ɹˈid | equal | A weekly habit; present and past are both possible. |

6,232 of 6,272 whitespace words agree (99.36%). 1 worse.
All 513 hand-judged targets in `tests/heteronyms.tsv` agree. A separate
204 contrasts in `tests/pronunciations.tsv` also pass. Each row gives the
normalized sentence, one-based whitespace position and exact target sound,
including punctuation. This lets two occurrences of “that” in one sentence
have different stress. Those 204 judgements are not extra oracle matches
and do not enter the agreement percentage. These are development
results, **not** a blind estimate of accuracy: the label file includes
project sentences. No audio was played.

## Short words and compounds

- A capitalized name is not an all-capitals word. Mixed-case prose uses
  letter names for selected initialisms that also have dictionary readings,
  including WHO, LED, SAT, DOE, GI, MOD, BA, MA, MD, ER, DA, IT and US. Check
  an uppercase stem before a lower-case plural or possessive ending (`APIs`,
  `WHO's`). This does not turn NASA into four letter names.
- Read `PhD` as P H D, with a final /z/ for `PhDs`. In short names such as
  `AT&T`, `Q&A`, `R&D` and `B&B`, the ampersand becomes “and”. Only a
  written `&` next to a single capital cues spelling the two capitals on
  the other side. `Lexicon.read_sentence` uses the original mark positions
  saved by the normalizer. Keep the plural on the final letter of `M&Ms`.
  Literal “NO and I” and “AT HOME” stay prose.
- In a fully capitalized sentence, capitalization alone no longer turns the
  words of “WHO LED US HERE?” into initials. Keep ordinary readings for
  WHO, LED, SAT, DOE, IT, US, AM and the article A. A single initialism or
  an unpunctuated list of recognized initials is not a sentence. This is a
  local convention on normalized text, not an infallible way of spotting
  the name of an organization in a headline.
- For a letter joined to a word by a hyphen, prefer the whole dictionary
  entry, including KittenML's CMU supplement. Otherwise use the letter name
  with primary stress and weaken the second part (`v-neck`, `C-style`).
  Ordinary compounds such as `well-known` and `twenty-one` keep their rules.
- The tagger keeps a trailing plural possessive for context (`parents’
  house`). It uses subject number for `graduates` and habitual `read`, and
  checks for a later predicate before treating `used to` as a past habit.
  Compare “the dam used to supply water” with “the key used to open the
  door is missing”. Local cues also separate noun and verb readings of
  `uses`, `associates`, `close` and `digest`, and particle “bring **in**”
  from “in Paris”. Stress on `that` still depends on the surrounding words;
  the rules cannot tell what a speaker is pointing at.

## Rebuilding the dictionary

In the same LAB Python environment (misaki 0.9.4), `python tools/lexicon.py`
checks the SHA-256 values of its five inputs and builds `data/english.lex`.
US gold takes precedence over silver; KittenML's CMU conversion supplies
missing words and conflicting folded readings for accented spellings (`~`
keys). Supplemental -s and possessive forms are omitted only where the US
stem and suffix rule already give the identical reading. On a miss the
original spelling still goes to `guess`.

271,515 sorted entries use prefix compression in pages of up to
512 rows. The reader searches the page index in place and inflates one page
per lookup. The file is 1,926,638 bytes including a 70,480-byte
compressed tagger after the last page. `voice/text/book.blood` validates
the entire file by digest before trusting offsets. Intentional changes to
inputs or compression require reviewing this digest; when updating the
oracle, review its digest in `tests/lexicon.py` too.

## Choosing a reading

`LAB/fixtures/lexicon-149be519d9a6.tags` contains KittenML spaCy token/tag pairs on
49,978 lines of documentation prose from LAB's Python environment and
19,427 project sentences (including generated variations of everyday
constructions). Labels stay in LAB. The builder shuffles sentences with
seed 421 and reserves 6,940 of 69,405 (10%) before counting word priors
or training. The 1,095 known project examples are development material,
so the holdout comes from the documentation and everyday variants.
It trains eight passes over positions with a possible choice. Features are
the word, two neighbours each way, their endings, word pairs, boundaries,
and combinations of their most frequent coarse tags. The runtime has
a 16 KiB hashed prior and 16,384 rows of twelve 8-bit averaged weights (212,992 bytes in total).
The classes separate finite past from participle and adjective from adverb;
`that` groups relative and conjunction readings, `in` groups particle and
adverb, and the VBP variants of read, reread and wound follow misaki's past
reading. Final weak words use the dictionary's `None` variants. A few
meaning and tense corrections account for teacher errors such as lead the
metal or a tear in cloth. At clause boundaries, the learned prior for the
next verb helps distinguish a new subject (“and **that** happened”) from a
reported clause (“and that they left”). The same prior helps recover the
tense of *read* when the main verb is beyond the two-word window. These
adjustments do not change the trained weights. The additional 31 oracle
sentences and 38 judgements were not added to the training fixture.

**Holdout: matching coarse tags / occurrences**, before meaning corrections.
These are teacher agreement, not human judgements. Counts include only
spellings represented in the withheld tenth. Small counts are noisy, and
templated examples can have similar neighbours in both sets.

absent:1/1 abstract:12/12 abstracts:1/1 abuse:12/12 advocate:2/2 affect:3/3
affects:16/16 aggregate:1/1 alternate:5/6 appropriate:15/16 approximate:5/6
arithmetic:5/5 attribute:27/28 attributes:31/33 augment:2/2 augmented:1/1 axes:17/17
cleanly:1/2 close:69/71 closer:9/9 combine:7/8 combines:1/1 compact:1/2 complement:4/5
compound:3/3 compress:1/1 concert:2/2 conduct:7/7 conducts:1/1 conflict:5/5
conflicts:2/2 conjugate:2/2 consists:5/5 console:3/3 construct:14/15 constructs:4/5
content:20/22 contents:7/7 contest:1/1 contract:13/14 contracts:7/7 contrast:2/3
convert:34/36 converts:22/25 coordinate:8/8 coordinates:19/19 decrease:7/7
delegate:1/2 delegates:1/1 deliberate:8/8 desert:2/2 designate:0/1 diffuse:1/1
digest:3/3 discard:1/2 discount:2/2 document:8/8 documents:2/2 duplicate:5/5
duplicates:1/1 elaborate:24/24 estimate:7/9 estimates:29/29 excuse:24/24 excuses:6/6
exploits:1/1 extract:11/13 extracts:2/4 fragment:3/3 fragments:2/3 graduate:1/1
graduates:3/3 house:42/42 houses:21/21 implement:8/8 implements:9/10 import:14/14
imports:18/19 in:1105/1121 increase:7/7 increases:9/10 infix:0/2 insert:9/9 inside:8/8
invalid:22/22 invert:1/1 invite:3/3 isolate:1/1 jagged:2/2 learned:5/5 live:72/74
lives:74/75 minute:4/4 mismatch:1/1 mismatches:2/2 moderate:0/1 moderates:1/1
nearby:4/4 object:146/151 objects:44/46 offset:9/11 offsets:4/4 overall:0/1
overflow:5/5 overhead:2/3 overlap:11/11 overlaps:1/1 overloads:2/2 override:17/17
overrides:3/5 perfect:3/4 permit:6/6 permits:2/2 predicate:3/3 predicates:3/3
preload:1/1 present:37/37 presents:16/16 proceeds:2/2 produce:36/36 progress:10/10
project:17/17 projects:6/6 ragged:1/1 read:171/178 rebel:2/2 rebound:1/1 record:37/39
records:39/39 redirect:1/1 redirects:1/1 refund:11/11 refunds:17/17 refuse:9/9
reject:3/5 replay:3/3 replicate:1/3 reuse:8/8 reuses:1/2 revert:1/1 rewrite:3/4
rewrites:1/1 segment:5/5 segments:7/7 separate:12/13 separates:2/2 subject:6/6
survey:6/6 surveys:2/2 suspect:8/8 suspects:2/2 tear:11/11 tears:29/29 that:1034/1070
transfer:9/10 transfers:1/1 transform:37/38 transforms:4/4 transport:11/11
truncate:0/2 underscore:1/1 update:21/23 updates:10/11 upgrade:0/1 upload:1/3
uploads:1/1 upset:4/4 use:158/163 used:154/157 used-to:104/108 uses:44/45 wind:27/28
winds:39/43

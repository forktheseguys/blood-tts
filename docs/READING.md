# How English text is read

`voice.text.normalize(text)` returns a string for the English phonemizer.
`voice.text.sentences(text)` returns the individual `Sentence` records used to
make it. For streaming, create `voice.text.Sentences.new()`, consume every
record returned by `feed(piece)` and finally those returned by `finish()`.
Each piece is a Blood string (complete UTF-8 characters). A piece boundary has
no linguistic meaning, even in the middle of a number, initial or line ending.

Each record has `words` and `paragraph_end`. The words contain only English
letters, apostrophes, hyphens, spaces and `, . ! ? ; : — … " ( )`. No letters
after expansion means no record: an emoji or punctuation alone is silent.
The sentence count in `tests/readings.tsv` is **before** short sentences join.

## Sentences and utterances

- A blank line ends a paragraph; one newline is a space. CRLF counts once.
  A sentence-ending mark waits for a gap and the next complete word, or
  the end of input. The first digit suffices for a numeric reference: in
  `Fig. 2A` it is the `2`, not the trailing `A`, that settles the dot. Silent trailing tokens (such as a smiley or `===` divider) do not steal
  the last spoken sentence's paragraph flag. Keep attached closing quotes
  and parentheses with the mark.
  `?!` has one boundary. After a quoted question or exclamation a lower-case
  attribution stays with the quote.
- Be conservative with dots: do not split before lower case, within a token,
  after initials or common titles, or between a list label and its item.
  `I read it. He did not.`
  splits; `Dr. Smith`, `Gen. Lee`, `J. R. R. Tolkien`, `The U.S. economy` and
  `at 5 p.m. on Monday` do not. After a time, unit, street, calendar name,
  company or personal suffix, split only before a likely sentence starter
  such as `He`, `The` or `Then`. A capital or a number alone isn't enough:
  keep `p.m. Monday`, `Jr. Day` and `5 ft. 6 in.` together. Keep the final
  period at an actual boundary. For initials and dotted acronyms, retain the
  pause before likely starters even when keeping the text in one record.
- After converting each `words` string to phonemes, pass them and the flag to
  `voice.text.Utterances.new()`'s `add(phonemes, paragraph_end, words)` and drain
  `finish()` at EOF. These return vectors of phoneme strings. The unit is a
  Unicode scalar in the phoneme stream (including spaces and punctuation),
  **not** a byte or a letter in the input. Hold fewer than 25 symbols to join
  the next sentence in the same paragraph. The [automatic clause rule](STREAM.md#long-sentences)
  examines each sentence before that join, using normalized words to guard
  ambiguous marks. Above 350, cut at the last clause
  mark in the window, otherwise at a space, otherwise at 350. This stage
  doesn't require a lexicon or infer pronunciation from English word length.

## Opening pause

The start token predicts where the first phoneme begins. We search from
450 ms before the end of that token, or from the beginning of the sound
if the token is shorter. We use 5 ms blocks (120 samples) aligned to the
original waveform. Files and streams start 10 ms before the first block whose RMS
exceeds −34 dB relative to the utterance peak, or at the beginning if
there is less than 10 ms to keep. Both ends have 5 ms fades.

A single block counts: the burst at the start of “Quietly” or “Twelve”
can be followed by a gap. This also keeps some soft sound before clear
speech. In the KittenML study the median pause to two consecutive blocks
above −30 dB was 25 ms. A few short utterances by Max kept up to about
220 ms of soft sound.

## Rules and differences from KittenML

The starting point is KittenML's [tts_norm.py](https://github.com/KittenML/KittenTTS/blob/7dbd28f8d5183a2c1657675977813c91fb6d2c0c/kittenml/kittentts2_tiny/frontend/tts_norm.py)
(Apache-2.0). The rule lists and priorities are adapted, not an invocation
of the Python normalizer. These are the intended differences:

| Area | Blood reading and differences |
| --- | --- |
| Scanner | A forward scan of letter runs, digit runs and symbols replaces successive regex substitutions, `num2words` and reliance on later processing by misaki. Whitespace between tokens matters, e.g. `1,234` versus `1, 234`. Expansions are not scanned again. The sentence and phoneme grouping above are additional stages. |
| Unicode | Instead of full NFKC, fold full-width ASCII, common Latin accents (including `ř`, `Š`, `ğ` and `Ł`), combining accents, curly quotes, prime marks, hyphen variants and the minus sign. Treat unsupported characters, markup and controls as separators; no generalized transliteration. Retain the em dash, ellipsis and colon rather than converting them to hyphen, three dots and comma. Keep written `...`. Separate words around spoken symbols and punctuation, but keep contractions, hyphenated words and quotes together. |
| Numbers | American cardinals through one quadrillion, without internal commas or “and”. Larger values and runs longer than 16 digits are read digit by digit. A decimal uses “point” and each written digit, even trailing zeroes; accept a leading dot. A minus can introduce a number or currency. Keep a hyphen joining letters to digits (`COVID-19`). Numeric and clock ranges use “to”, including en and em dashes. Read `0..16` as a range and `32x32` as “thirty-two by thirty-two”. Attached ordinal suffixes select ordinal readings. Embedded digits (`Q3`, `B2B`) expand separately without guessing a unit or scale. |
| Years | Bare four-digit 1100–2099 in prose, including range endpoints, normally split into pairs (`1905` → “nineteen oh five”, `1900` → “nineteen hundred”). Use “two thousand” through “two thousand nine”, then “twenty ten” etc. Plural decades get spoken plurals. Grouped numbers, decimals, amounts and measurements are not years. |
| Dates | As in KittenML, year-month-day or US month/day/year, month 1–12, day 1–31, not full calendar validation. Use two- or four-digit slash years; 00–49 go to the 2000s, 50–99 to the 1900s. Say the month, ordinal day, comma, year. Also read a day after a month name or abbreviation (dot optional) without requiring a year, accepting an ordinal suffix. Lowercase `march` and `may` stay words; other month names and undotted month abbreviations before a day may be lowercase. A following count word like “miles” or “times” favors a quantity rather than a day. Use ordinal days at both ends of a day range. Say “to” between dates across months and between calendar names (`Mon.-Fri.`). Supply a comma before a following four-digit year if absent. A day before a capitalized full month and four-digit year reads as “the twentieth of December, nineteen ninety-six”. |
| Times | Hours 0–23 with two minute digits 00–59, or 1–12 with AM/PM. After a ratio, score, scale or odds label a colon means “to”. For an unlabelled pair, see below. Use “oh” for 01–09, “o'clock” for :00 without a suffix; hour zero becomes twelve AM. Dotted and plain suffixes are capitalized. Keep a sentence-final dot but not the one before a closing parenthesis (`at five PM)`). A weekday, date or time zone following `a.m.` or `p.m.` stays attached. Before an unfamiliar capital, keep the pause without forcing a split. Do not consume a suffix that is part of another word. |
| Phones and versions | Read US 3-4 and 3-3-4 groups digit by digit, with commas between groups. Handle area parentheses, optional country 1 and common separators. Local numbers need an attached hyphen. Prefer a range before a count noun or for a round thousand endpoint (`500-1000 words`), unless a phone cue or leading zero in the last group suggests a number. The same seven digits can be ambiguous. Also say “plus” and individual digits for international numbers with a non-US country code attached to `+`, at least two more space-separated groups, 8–15 digits overall. Dotted versions with three or more parts use cardinal components, and a final `.x` is “point x”. Attached `v` adds “version” and allows fewer parts; uppercase `V` needs a dotted version (`V8` stays a label). |
| Currency | Prefixes `$`, `€`, `£`, `¥` select dollars, euros, pounds and yen. Use exact written digits, not floats. Read a trailing `¢` as cents; a single currency sign on a price range belongs to both ends (`$5-10` → “five to ten dollars”). Dollars and euros add nonzero cents with “and”; pounds take a bare two-digit tail (`£3.50` → “three pounds fifty”). Yen and precision beyond cents use decimals. K/M/B/T or a scale word after currency give thousand through trillion with plural units, ignoring case. Preserve decimal digits even for a whole-valued magnitude. A slash on a price introduces a rate (`$15/hr` → “fifteen dollars per hour”, `$25/month` → “twenty-five dollars per month”). Outside currency use attached capitals for scales, except in street addresses, running distances, display resolutions and after labels such as `Seat`, `Apt.`, `Fig.`, `Grade`, `Class` or `Exit`; do not use a letter from `T-shirt` or `B.C.` as a scale. |
| Units | Use American spellings, including “kilometer” and “liter”, and singulars at one, including foot, inch and degree. Add meters, grams, milligrams, teaspoons, tablespoons and binary KiB/MiB/GiB; `g` and `mg` are units but `G` and `MG` stay letters. Use “inches” for attached `in`, an isolated `6 in`, dotted `in.` or a dimension such as `3 in wide` or `2 in by 4 in`, not “3 in the morning”, “let 3 in” or “1 in 5”. Paired marks after numbers, as in `5′6″`, mean feet and inches. After `per`, use the singular (`per lb`). Accept `sq` and `sq.` before a length unit. After a measurement, read a slash before another unit or time interval as “per”: `5mg/kg/day` is “five milligrams per kilogram per day” and `120 beats/minute` is “one hundred twenty beats per minute”. Suppress the internal dot of a compound measure or a continuation (`6 ft. tall`). `°C` and `°F` give degrees Celsius and Fahrenheit. `%` gives percent. KittenML's other mathematical and commercial symbols are spoken; a prime on a single unquoted letter before `=` is “prime”, and a run of three or more equals signs is a silent divider. Unsupported symbols separate words. |
| Fractions | Keep “a half”, “a third”, “a quarter”, “an eighth”; plural halves and quarters are irregular. Other small fractions use a cardinal numerator and ordinal denominator. Also recognize single-character halves, thirds, quarters and eighths. Join a whole and a proper fraction with “and”. A zero denominator is not treated as a fraction. For slash pairs with other common meanings, see below. Do not read part of a slash-separated code like `96/9/EC` as a fraction. Say “slash” next to digits when a tight slash is not part of a recognized date, rate, address or fraction. |
| Abbreviations | Expand a fixed list of titles (including `Drs.`, military and public offices), days, months, business and reference abbreviations (see `voice/text/names.blood`). Keep `et al.` and `et. al.` with their references, `Ph.D.` as `PhD` (P H D), `Ph.D.s` as `PhDs` and `Tech. Rep.` as “technical report”. Require numbers after `Fig.`, `Sec.`, `Ch.`, `No.`, `Nos.`, `pg.` and `ca.`; allow a numeric or single capital apartment label (`Apt. B`), but leave ordinary “apt” alone. Read a dash and preserve initial zeroes in numbered report identifiers like `No. 92-02` and `Report 07-49`. `est.`, `min.` and `max.` as modifiers need an amount. Uppercase acronyms like `EST` stay intact. Dotted calendar abbreviations need an initial capital outside dates. Use “Honorable”, “Mount”, “Fort”, “et cetera”. `e.g.` and `i.e.` introduce “for example,” and “that is,” without doubling a written comma, colon or semicolon. The isolated `etc.` fixture has no spoken period; in prose a final `etc.` keeps the period. `St.` before a name is Saint; a terminal position, a direction, a sentence starter, a house number before the street name or an earlier `St.` favors Street. With address evidence, `Dr.` is Drive rather than Doctor. After street suffixes, directions continue the address; other capitals retain a pause. Initials lose internal periods (`E. G. White` is a name, not “for example”), dotted capitals become acronyms; leave undotted acronyms like NASA and FBI intact. |
| Roman numerals | Read uppercase I through XX in context, not isolated letters. Chapter and section labels take cardinals, world wars capitalized cardinals, familiar royal names “the” and an ordinal. Default to the pronoun `I`. A capitalized `World War`, `Chapter`, `Part`, `Act`, `Section`, `Book`, `Volume`, `Type` or `Class` can introduce a numeral even before another word (`In Act I the hero dies`, `World War I changed the map`). Avoid contractions and likely relative clauses; lowercase in “the class I took” does not mark a title. Also recognize explicit references such as `read chapter I carefully`, `World War I ended` and `Elizabeth I ruled`. These are finite patterns, not a grammar. |
| Addresses | Instead of “link” or “email address”, speak host labels and mail components, saying “dot”, “at”, “dash”, “underscore” and “plus”. Omit a web scheme and URL path/query. Keep `www` and sentence punctuation. Recognize HTTP(S), www and common bare domains; not a full URI parser. Also speak tight dotted labels such as `notes.txt` and `X.509`, and slash paths with a file extension such as `src/read_me.txt`. Read five digits one at a time after a ZIP or postal-code label, or a city, comma and two-capital state code. A ZIP+4 adds “dash” and four digits. |

## Ambiguous short forms

The scanner uses nearby words, punctuation and the written digit groups. It
doesn't know the subject of an article. A bare name or an uncertain sentence
boundary is not by itself evidence for an expansion or a cut.

- **Names and titles.** “I saw Jan.” and “the Sun.” keep the name and noun.
  A calendar cue such as “in Jan.”, “on Sun.”, a range, or a following date
  allows the month or weekday. “Sun, Jan 3” includes a date; “Sun, Jan and
  Sue” does not. A title before a name (`Det.`, `Pvt.`, `Fr.`, `Supt.`,
  `Atty.`), `Mass. Gov.`, `Co. CEO`, `Ct. Apt.`, `Hwy. 101`, `Rt. 9`,
  `Cf. Smith` and `pg. 5` do not start a second sentence.
- **Clocks and scores.** With no other cue, `16:09` is a time, but `16:9`
  and `3:1` say “to”. Three time fields are hours, minutes, seconds. A
  minute count beyond the clock range (`24:30`), or a race followed by
  “in”, gives minutes and seconds. Skip zero parts of a duration. Attached
  `1h 30m` means “one hour thirty minutes”; `30m` alone still means meters.
- **Slashes.** Prefer a complete date with a year. A short pair like `5/20`
  can be a US date when the day is above twelve (except sixteenths), a
  leading zero is present or a date cue such as “on” precedes it. Keep
  fractions in mixed numbers and before “of” or a measure. `9/11`, `24/7`,
  `20/20` and percentage splits like `50/50` say the two numbers in order.
  A pressure-shaped pair (`120/80`) says “over”. These are guesses: write
  out a month or a fraction to make the distinction explicit.
- **Codes and counts.** Call and dial cues favor three individual digits,
  as do standalone `911` and leading-zero codes of three or more digits
  (`007` → “zero zero seven”). A count like `911 tickets` stays a number.
  “The 49ers” becomes “the forty-niners”; “class of ’08” ends in “oh eight”.
  Prefer letters for bare `3M`, `5K` and `10K`; a currency sign, a decimal,
  a plural count or financial context can select the magnitude instead.

The current suite has 1,030 readings and 663 incremental split examples.
`tests/readings.tsv` contains raw text, reading and sentence count, separated
by tabs. `tests/splits.tsv` has one sample per line. Run `sh checks/normalize.sh`
with `lint`, `tests`, then `check`. Blood loads the whole workspace and runs
the normalization tests in the text package. Timing is reported,
not used as a wall-clock failure on a busy machine.

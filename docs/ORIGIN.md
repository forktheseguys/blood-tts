# Origin

The blood-tts authors wrote the engine in Blood. KittenML made the model.
The notes below record inputs per part, including tools used for testing
rather than shipped with the engine. See the
[third-party notices](../THIRD-PARTY.md) for the licences.

## Foundation

- Tensor readers: KittenML's English weights and G2P weights, including the
  JSON descriptors and little-endian float data. Style reader: the stored
  ZIP entries and NumPy headers in KittenML's `voices_en.npz`.
- Voices and tokens: KittenML's `config.json`, `vocab.json` and
  `kittenml/kittentts2_tiny/model.py` at 7dbd28f8d518. We deliberately map
  both parentheses to a comma even when listed as separate symbols in the
  vocabulary, as required by the blood-tts token contract.
- Noise: `networks/istftnet_mini_2.py` in the same KittenML tree (uniform
  start phases except the fundamental and independent standard normal noise).
  Plan layout, model revision and checksums follow the project specification
  and brief.
- Original command, scripts and tests. Blood 0.0.23 guides, standard library,
  and notices; Python tests use NumPy and safetensors to read the model
  independently. License terms from the Blood distribution and the Apache
  appendix from KittenML's license.

`sh checks/origin.sh` scans tracked paths and contents for the home directory
and any names listed in `BLOOD_TTS_PRIVATE` (space-separated). The guide
and licence checks verify the attribution and notices separately.

## Baseline

The timing code, parallel CPU probe, sample texts, test producers, checks, analysis and tables were written for this project from the measurement requirements, using Python and macOS `/usr/bin/time -l`.

The joined-window experiment was written from the study description. It calls KittenML's KittenTTS (`kittenml/kittentts2_tiny` model, English frontend, `torch_model` and generator in `networks/istftnet_mini_2.py`) on KittenML's Kitten TTS 2 Nano English model, voices and G2P files. The LAB Python environment supplies the runtime, including PyTorch, Transformers, misaki and spaCy. No model code or weights are vendored here. The sentences are original. No planning script was reused.

The study check repeats all 60 window tests on the model.

## Oracle

The blood-tts authors wrote the probes, mapping, tests, sentences and
network description. We used KittenML's Kitten TTS 2 Nano
English model files at `0843ae614780b04e4260c91b601e374c4b81250d`
(config, vocabulary, voice pack, float weights, BART, ONNX graph) and
KittenML/KittenTTS `7dbd28f8d518`, Apache-2.0. Specifically:
`kittenml/kittentts2_tiny/model.py` for inputs, `frontend/english.py`
and `phonemize_v1.py` for pronunciation, `torch_model.py` and
`networks/{modules,istftnet_mini_2,custom_stft}.py` for network semantics.
Phoneme strings are KittenML EnglishG2P outputs for our text. The tools
invoke KittenML's own TorchModel and BART fallback in LAB. No model,
third-party implementation or dictionary is bundled with those tools. The derived graph,
weights and numeric traces remain local test data. No audio was played.

## Kernels

- Operator layouts, gate order, normalizations and activations: KittenML model as described in this project's MODEL.md. Original Blood implementations and independent scalar equations in the tests.
- Tiling, job partition and polynomial range reductions: written for this task using Blood v0.0.23's guide and std library (simd, tasks, f32/f64 math, perf). Exact GELU uses standard erf. Trigonometry and exp have standard-library fallbacks.
- Throughput: own timing harness, parallel CPU load measurements, planning cost estimates. No external kernels or dependencies.

[The generator](../voice/net/win.blood) uses one-dimensional Winograd
minimal filtering. The method is described by Andrew Lavin and Scott Gray,
[Fast Algorithms for Convolutional Neural Networks](https://arxiv.org/abs/1509.09308)
(CVPR 2016). We derived the constants for `F(6,3)` and `F(5,4)` by polynomial
interpolation. Both need eight points: 0, ±1, ±2, ±½ and infinity.

For each finite point `a`, take `P(t) = t(t²−1)(t²−4)(t²−¼)`. The input row
is the coefficient vector of `P(t)/(t−a)` in ascending powers. The filter
row evaluates the tap polynomial `g(a)` times `1/P′(a)`: −1 at zero, −2/9
at ±1, 1/90 at ±2 and 32/45 at ±½. The last pair uses `4g(a)` times 8/45.
Multiply the two results and weight by `a^j` for output `j` starting at zero.
At infinity use the coefficients of `P(t) = t⁷−5.25t⁵+5.25t³−t` and the last
tap; add that product only to the last output. For seven or eleven taps,
use groups of four, padding the last group with a zero.

## Normalization

The English reading rules, in particular abbreviation and unit lists, date,
time and numeric conventions, are adapted from KittenML's
`kittenml/kittentts2_tiny/frontend/tts_norm.py` in KittenTTS revision
`7dbd28f8d5183a2c1657675977813c91fb6d2c0c` (Apache-2.0). The Blood scanner,
number wording, Unicode handling, sentence stream and utterance grouping
are original implementations for this project's D4/D5 and section 5.5.
[READING.md](READING.md) documents the changes. No Python normalizer,
`num2words`, model or pronunciation dictionary is required to normalize text.

The fixture examples start with the project specification, with additional
cases from this project's normalization review and original contrast cases.
The context rules for ranges, labels, titles and mixed quantities address
those examples. This revision repairs the project's previous normalization
files. The reading survey used only documentation and licence prose from
the designated Python environment and Blood toolchain share directory as
input, not as implementation sources. Tests and scripts use Blood 0.0.23's
guide and standard library, the project's common checks and Python's
standard library.

## English dictionary and phonemizer

This revision repairs the project's LAB-supplied lexicon baseline.
The implementation uses Blood's guides and standard library, the US lists
and KittenML's `frontend/english.py` and `phonemize_v1.py`. `tools/phonemes.py`
records the front end on D4 input without normalizing it a second time.
Accented spellings follow the fallback in `english.py`. Judgements are ours;
the regression set includes supplied review examples.

The averaged perceptron is our own implementation. Training tags came from
KittenML's EnglishG2P (`g2p.nlp`, spaCy tok2vec and tagger) on English text
from documentation and docstrings under LAB's `py/venv/lib`, and on the
project corpus and variations of everyday sentences written for this task.
Comparison probes also used prose from the Blood toolchain's `share/skill`.
The LAB-only tagged fixture is pinned by name and SHA-256 in `tools/lexicon.py`.
No documentation text, tagged sentences or spaCy library is shipped in
`english.lex`; it contains our hashed weights and tag priors.

### Pronunciation data

`data/english.lex` contains modified pronunciation data from hexgrad's
[misaki](https://github.com/hexgrad/misaki) 0.9.4 (`us_gold.json` and
`us_silver.json`, Apache-2.0; see LICENSE). KittenML's Kitten TTS 2 Nano
`g2p/cmu_misaki_us.json` supplies additional words converted from CMUdict
(Carnegie Mellon University). We merged the lists, folded the flap and
glottal stop to model symbols, encoded variants (including conflicting CMU readings for accented keys)
and compressed sorted pages. The tag-selection weights were trained from
outputs of the English front end’s spaCy tagger (en_core_web_sm).
KittenML's [KittenTTS](https://github.com/KittenML/KittenTTS) English
front end (Apache-2.0) is the source of the comparison readings and the
reference for the pronunciation rules.

## Text networks

- ALBERT, text CNN, recurrent layers, style conditioning and durations:
  original Blood code using this project's kernels and `docs/MODEL.md`,
  checked against KittenML's English Nano checkpoint and the converted
  ONNX weights. The two sets of weights are not interchangeable.
- Word guesser: KittenML's `g2p/g2p_bart_en_us` config (the two alphabets)
  and model, and `Fallback._bart` in KittenML/KittenTTS's
  `kittenml/kittentts2_tiny/frontend/english.py` for splitting, generation
  limits and final substitutions. Model revision
  `0843ae614780b04e4260c91b601e374c4b81250d`, KittenTTS `7dbd28f8d518`,
  Apache-2.0. The Blood implementation caches the decoder's projected
  prefix and ignores unsupported characters before splitting.
- Tests and driver: original code using Blood 0.0.23 guides and standard
  library, and this project's locked KittenML traces via NumPy and
  safetensors. No weights or third-party runtime shipped here.

## Sound network

- Original Blood implementation of the KittenML Nano English frame networks,
  harmonic source, STFT pair and generator. Tensor names, shapes and equations
  come from the pinned KittenML model and this project's `docs/MODEL.md`.
  Uses the existing `voice` readers, noise source, `voice.net` kernels and
  Blood 0.0.23 standard library. No extra inference runtime or copied weights.
- `app/stages_sound.blood` reads the Plan, style and noise from the project's
  locked KittenML traces. `tests/net-sound.py` uses their ONNX Runtime and
  PyTorch targets and recorded floors, and implements the same log-mel metric
  as the project's `tools/early_sound.py` in NumPy.
- The full call is `voice.net.sound(weights, plan, style, voice.Noise.seeded(2718), threads)`.
  It returns mono f32 samples before any trimming or fades. For early sound,
  `decode_sound` produces 80 Hz frames. `sound_window` gathers the requested
  `(start, count)` spans in order before generating sound, then returns the
  selected span. Supply a fresh noise stream for the joined length; one frame
  here is 300 samples, half a duration frame. `generate` runs the full second
  stage on the original coarse features and pitch with a fresh stream.

## First sentence

The command and WAV writer implement D2 and D9 using Blood's standard
library (`Stdio`, `Bytes`, `Fs`). As in Blood's `defer` example, the writer
opens the destination for truncation and closes it even on failure. This
writes through symbolic links and works with `/dev/null` without a rename.
The reader joins the project's sentence
splitter, dictionary, BART, text and sound stages. The end trim, original clipping,
120-sample fades and 3,600-sample gap follow KittenML's `KittenTTS2Tiny`
`_chunk` and `generate` in `kittenml/kittentts2_tiny/model.py` with the
file hashes recorded in `tests/fixtures.lock`. For each utterance we start
with seed 2718. The task’s KittenML study supplies the opening rule:
search from 450 ms before the start token ends and keep up to 240 samples (10 ms)
before the first 5 ms block above −34 dB RMS relative to peak. See
[the opening-pause limits](READING.md#opening-pause). Tests compare
the cut with the full decoder output across ten voices and three speeds.
No listening was involved. The [fixed gains and smooth peak limit](STREAM.md#voice-levels)
are local additions, calibrated on this project’s audio tests.

`tools/first-sentence.py` generated `tests/first-sentence.json` offline
using KittenML's English front end and PyTorch float32 checkpoint. All
20 phoneme strings and duration vectors match; there are no deviations
or rounding exceptions. Checks read these stored values.

## Audio regression tests

The 30 recordings in `tests/audio.json` describe WAVs produced by blood-tts.
The corpus and checks were written for this project. KittenML's
`kittenml.kittenasr` and its cached `KittenML/kitten-asr-tiny` model are
used for transcription only. Tests use NumPy and num2words. None of these
tools or weights ship in the synthesizer. On the automatic two-part long
reading the recognizer writes “passed the fields” for “past the fields”
(1 substitution in 368 words). The test also transcribes the unsplit
reading separately and requires an exact word match.

## Session

The session, CLI loop, cancellation plumbing, example and checks
were written here using the existing sentence, speech and KittenML network
code in this workspace. The Blood 0.0.23 guides and standard library
explain ownership, mutexes, atomics, tasks (`PoolTasks`), bytes, clocks and standard I/O.
The memory test alone uses Apple's Darwin `malloc_zone_statistics` interface
as documented in the macOS SDK's `malloc/malloc.h`. The timing probe uses
this project's baseline procedure. Test phrases are short originals and
existing workspace examples. No outside engine sources or tests were used.

## Early sound

Written here from this project's joined-window study and D6,
KittenML's generator as described in MODEL.md, the existing Blood decoder,
stream code and Blood's standard library.
The trim regressions use this project's 22 review examples from
`early-replays.json` and 40 new sentences written here.

## Speed

Profiled our own Blood executable. Changes use the existing implementation,
KittenML model and stored stage outputs, the documented network equations
and Blood 0.0.23 documentation and standard library.

## Product

The command help, API guide, examples build and end-to-end checks follow
our command and session code, the Blood 0.0.23 guides and standard library,
and the macOS sandbox interface. The README uses the project's requested
blood-stt README as a style reference, not as an implementation source.
The follow-up tiling and reduction
changes use the existing kernels, Blood SIMD and the project profile. The
parallel source uses the model's linear mixer, the projection of independent
normal samples described in our spec and Blood's seeded generator. We
calculated runtime damage checks from the same KittenML files verified by
the installer. See [the library guide](STREAM.md).

The model licence comes from KittenML's Nano model card, the reading rules
from its KittenTTS release. Pronunciation data and notices are described
above. The CMUdict notice is the LICENSE distributed beside cmudict.dict
in the cmudict 1.1.3 package. The Blood distribution supplies the
standard-library notices.

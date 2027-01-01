# Pulling speech

## Add the library

Use Blood 0.0.23. Keep `voice/` as a workspace member and add
`Dep { name: "blood-tts" }` to your app's `deps`, as in
[the app package](../app/package.blood) and [workspace](../workspace.blood).
The library has no outside Blood dependencies. Give it the complete model
folder installed by `tools/get-model.sh`, including `english.lex`. Keep
these files unchanged while opening them: the loader uses read-only
mappings. A missing, damaged or incompatible file can raise
`voice.ModelError`; reinstall into a fresh folder rather than mixing revisions.

## Optional prepared filters

When both program and model are available, the build or download script
saves the packed filters in `FOLDER/speech.pack` (about 71 MB).
To do it manually run `out/blood-tts --model FOLDER --prepare`. The CLI uses this file when present
and still checks the original weights. Regenerate a damaged or incompatible
cache with the same command, or remove just `speech.pack` to opt out.
Do not edit a mapped file in place. Preparation replaces the file atomically.
An interruption can leave `.speech.pack.blood-tmp-<pid>-<nonce>` behind.
The next preparation removes these files only for processes known to have
exited. Leave the empty `.speech.pack.lock` in place: it coordinates writers.

For the library, keep the mapping alive for as long as the model is in use:

```blood
let image = voice.speech_image(folder)?
defer { let _ = try image.close() }
let model = voice.Speech.open(folder, threads, image.view_of())?
```

A missing cache gives an empty view. Passing that view or omitting the third
argument packs the filters in memory instead.

## Start, feed and pull

Load `voice.Speech.open(folder, threads)` once. Resolve a speaker with
`voice.Voices.open("$folder/config.json")?.lookup("Eleanor")?`. The session
takes the returned **key**, not the display name. Run with `std.sys.Host` and
`std.tasks.PoolTasks` as in [the complete example](../examples/speak.blood).

```blood
let session = voice.Session.new(8)
defer session.close()
session.start(speaker.key, 1.0)?
session.feed("Dr.")
session.feed(" Smith is here.")
session.finish()
while true {
    let chunk = session.pull(model)?
    if chunk.is_empty() { break }
    std.sys.Stdio.write_out_no_sigpipe(chunk.view_of())?
}
```

- Use one owner for `feed`, `finish`, `pull`, `start` and `close`. Call
  `pull` on a worker, not a real-time audio callback: it does the synthesis
  before returning a chunk. Start each text with a positive worker count set at
  construction and a speed from 0.5 to 2. A new `start` discards unread
  samples and resets cancellation. A missing style is reported on synthesis.
- `feed` takes valid UTF-8 strings. Split anywhere between characters.
  Pull until empty **after each feed** for live delivery. Empty means
  “need more text” until `finish`; after `finish` or cancellation it means
  end. Extra finishes and feeds after finish don't add speech.
- The caller owns each chunk: at most 4,800 bytes (100 ms), mono 24 kHz,
  signed 16-bit little-endian, no header. Drain promptly to limit queued
  text. On long utterances, queue the opening chunks promptly: the pull at
  the crossfade runs the full generator. The session doesn't synthesize the
  next utterance ahead of time. There is no background producer.
- Splitting uses a completed lookahead word; a trailing dot alone doesn't
  rule out `Dr. Smith`. A blank line closes a paragraph. Fewer than 25
  phoneme symbols can join the next sentence within a paragraph. There
  are 3,600 silent samples (150 ms) between separate sentence groups. No automatic flush on a timer.
- `session.cancel()` can run on another thread, even during `pull`. It
  sets an atomic flag without waiting for the owner. Stop is idempotent.
  Idle buffers are discarded; active work observes the flag, joins its
  workers and discards the result. A chunk already handed off is the
  caller's to discard. Join old cancellers before starting another text.
  Always close the session, even part way through. Blood enforces this
  with linear ownership; the deferred close above covers errors too.

Without a text argument, `blood-tts -o -` reads standard input in pieces,
retaining an incomplete UTF-8 character across reads. It writes completed
utterances before EOF. Later input errors cannot retract bytes already
written. `-o FILE` still buffers the complete file. To run the example
from the repository root with the model installed (redirect output):

```sh
sh build.sh examples
out/speak > speak.pcm
```

## Long sentences

Files and streams use the same breaks. Above 170 phoneme symbols, prefer a
semicolon, colon or em dash to a comma near two fifths of the way through.
Above 340, try two marks near the thirds if the first cut is early enough.
Avoid names, numbers, single-word lists, quotes and parentheses. When no
suitable mark is available, make no extra cut. These are text decisions,
not timers. Each part is planned separately, so pauses and melody can change.
At a split within a sentence, keep the model’s natural pause at the mark
without adding the 150 ms used between sentences. Files use the same
session with the fourth `session.start` argument (`preview`) set to `false`.

Use `--clauses 1` for the unsplit reading, or 2 or 3 to force up to that
many parts at successive marks, even in shorter sentences (minimum 25
symbols per part). Pass the same number as the third argument of
`session.start` or second of `model.utterances`; omission selects automatic
mode. The model's 350-symbol limit still applies in all modes.

## Voice levels

Each voice has one fixed gain. Neither the text nor the volume of earlier
samples changes it. Files, stream openings and continuations use the same
value before fading or mixing. For the original levels and ±1 ceiling use
`--own-level` or `voice.Speech.open(folder, threads, image.view_of(), true)`
(pass `""` for the image without prepared filters).

We read all [30 texts](../tests/audio.tsv) with **each** voice at speed 1,
without extra clause breaks (`--clauses 1`). Before conversion to PCM we measured the
trimmed float samples without clipping. In each file we kept 5 ms blocks
whose RMS exceeded −34 dB relative to that file's peak. We pooled their
squared samples across the 30 files, then took the square root of the mean.
RMS below is in dBFS; peak is an absolute amplitude, including the streamed
openings. The last two columns were measured again on 16-bit output.

| Voice | RMS before | Peak before | Gain | RMS after | Peak after |
|---|---:|---:|---:|---:|---:|
| Eleanor | -13.56 | 0.99965 | 0.5599852 | -18.60 | 0.55980 |
| Martha | -16.07 | 0.73543 | 0.7475228 | -18.60 | 0.54976 |
| Serena | -12.38 | 1.26969 | 0.4887746 | -18.60 | 0.62059 |
| Iris | -20.72 | 0.67086 | 1.2763393 | -18.60 | 0.85623 |
| Grace | -15.14 | 1.07372 | 0.6715591 | -18.60 | 0.72106 |
| Edith | -15.96 | 0.94106 | 0.7382136 | -18.60 | 0.69469 |
| Otis | -17.55 | 1.07063 | 0.8862177 | -18.60 | 0.94882 |
| Vincent | -15.63 | 0.88272 | 0.7100042 | -18.60 | 0.62673 |
| Max | -22.57 | 0.51603 | 1.5801362 | -18.60 | 0.81539 |
| Danny | -18.73 | 0.75271 | 1.0149724 | -18.60 | 0.76397 |

For voice RMS `R` in dBFS and peak `P`, the target cannot exceed
`R + 20 log10(0.95 / P)`. Otis sets the lowest ceiling, −18.589 dBFS.
Round down to −18.6 dBFS and use `10^((−18.6 − R) / 20)`. No measured
peak needs limiting. For unseen material, magnitudes `x` above 0.95 pass
through `1 − 0.0025 / (x − 0.90)` with the original sign. This joins the
linear range with matching slope and tends to full scale. It never turns
other samples down. Individual sentences can still differ in volume.

## The first sound

Files always use the full model. Streams do too below 400 predicted
80 Hz frames (5 s before trimming). At or above that boundary we plan and
decode once. We pass **one** sequence to the generator: an opening and
probes of the rest of the utterance. For `F` coarse frames, round each
quotient down and clamp the probe count and width to the ranges shown:

| Speed | Opening (frames) | Probes | Width (frames) |
|---|---:|---:|---:|
| 1 | `68 + F/16` | `F/40`, 16–24 | `F/100`, 5–16 |
| below 1 | `64 + 3F/10` | `F/40`, 12–24 | 16 |
| above 1 | `80 + F/5` | `F/40`, 12–24 | 16 |

Timing never selects a path. The probes
are evenly spaced, including the first and last possible positions in the
remaining input. Both pitch and the 192 features follow those positions.
Each layer normalizes the joined sequence normally. No saved statistics.

Only the opening plays. Trim relative to its own peak, with the same 10 ms
lead-in as for a file. Discard the last 50 ms next to the probes and keep
another 30 ms (720 samples) for a linear crossfade. Once the caller has
pulled the unmixed prefix, the next pull runs the full generator on the
saved decoder frames, starting the noise sequence over at seed 2718.
Both passes use **one timeline**, counting samples from the start of the
untrimmed utterance. The opening's trim decides only where the stream
starts. A different peak can move the −34 dB decision by several 5 ms
blocks, so the stream may start earlier or later and be that much longer
or shorter than the file. If the opening and file discard `A` and `B`
samples, stream sample `i` maps to file sample `i + A − B`. The fade mixes
samples at those same absolute positions; it never skips or repeats speech.
From the last sample of the fade to the end the PCM is byte-for-byte the
file's at those positions. The session releases pending frames on completion,
restart, cancel or close.

The [original study](WINDOWS.md) used 16-frame probes. At normal speed the
new pass takes 173 frames at the 400-frame boundary, and **183 of 560**
at seven seconds before trimming. More context matters for repeated sounds.
On the 350-symbol case below, keeping the probes fixed at 16 × 6 cost
3.5923 dB log-mel. Growing them to 24 × 16 brought that down to 1.8412 dB.
At speed 2, the shorter schedule moved the same example's opening cut
by 4,080 samples relative to the file. Keep the old budget away from
normal speed, including for quiet attacks below speed 1.

### Difference from the file and time to finish

`sh checks/early-sound.sh check` compares actual 16-bit streams with WAVs
at normal speed. The [six sentences](../tests/early.py) include the medium
and long baseline texts. The long example runs both as one utterance
(`--clauses 1`) and with the default break. A disposable build counts frames entering the
generator at every stdout delivery. On Eleanor's 5.96 s weather forecast
with the shorter opening, the first 4,800 bytes came after **180 of 520**
frames' worth of work, including probes. Only later did the counter rise
to 700 (180 + 520). The uninstrumented command produced those same stream
bytes with 1, 4 and 8 workers and on repeat.

| Voice | Worst mel dB | RMS change dB | Largest jump ratio |
|---|---:|---:|---:|
| Eleanor | 1.8695 | −0.6394 to +1.0700 | 1.048 |
| Iris | 1.9965 | −0.4382 to +0.8846 | 1.014 |
| Martha | 1.4281 | −0.5313 to +0.3651 | 1.014 |
| Max | 1.4679 | −1.0793 to +0.9559 | 1.067 |
| Otis | 1.7009 | −0.2407 to +0.7594 | 1.077 |

Across 30 openings, median mean absolute log-mel difference was **1.2310 dB**.
Use the [study's filters and floor](WINDOWS.md) from sample zero through the
fade. Compare the largest adjacent-sample step across the fade, including
both edges, to the largest in the file's 40 ms centered on that fade. The
largest opening peak relative to the whole file was +0.603 dB. All 30
suffixes matched exactly at the corresponding positions in the file.
Both halves of the default long reading also passed for all five voices
(worst log-mel difference 1.6262 dB).

The queue budget starts at the first sample above 1% of the stream peak
and ends **before** the fade. Time the remaining work from delivery of the
first chunk through delivery of the first mixed chunk, pulling continuously.
The old queue assumed 100 ms of work per second. The eight-worker trace
used to size this pass took about 23 ms/s on a quiet Mac. At speed 1
reserve 68 frames for the pause and splice plus twice **31.25 ms/s** of
predicted audio. The check measures the audible queue after trimming
against that 2× budget (twice 100 ms/s at other speeds), independent of
machine load. All 30 openings, the 350-symbol case and the 62 extra
[trim cases](../tests/early.tsv) passed. This is not a real-time guarantee,
particularly with fewer workers.

A busy machine can exhaust the queue.

## Cancellation budget

The goal is about 10 ms of CPU work per worker between polls, not a
wall-clock bound on scheduling or allocator stalls. `Stop.requested` loads
an acquire atomic. At a stop, shape-preserving parallel kernels may leave
unused output rows zero; the enclosing stage checks the flag and unwinds
before those results can reach the caller.

| Work on one worker | Maximum unit before polling again |
|---|---|
| Convolution and transpose | Four rows (one at edges and on transpose); one four-row product per transformed filter panel |
| Wide text projections | At most 32 products of 6 rows × 16 outputs × 2,048 inputs = 6,291,456 multiply-adds |
| Attention, recurrent gates, GELU | One query head, or four queries over 128 keys or one 16-channel value block over at most 512 keys; one 128-unit LSTM step; 4,096 activations |
| Instance statistics and normalization | 4,096 values (1,024 groups of four or 4,096 scalars) per reduction block; one output row |
| Source and Fourier transforms | 256 source samples × 9 harmonics or 256 frames × 11 bins × 20 taps |
| Adaptive, residual and sample passes | 128 rows or 16,384 scalar elements; PCM packing at most 2,400 samples |

At the illustrative single-thread 2 GMAC/s in [KERNELS.md](KERNELS.md),
even the largest projection tile takes about 3.2 ms. Polls do not depend
on worker count or shrink the normalization window. This is a work estimate,
not a timing verdict. Text parsing, individual allocations, fixed-size
weight packing and freeing memory are synchronous, not real-time operations.

The check builds a second, instrumented copy for a complete 350-symbol
utterance with one worker. [The probe](../tests/polling.py) charges visits
to the heavy loops against the table, resetting the counter only on a flag
load and requiring the flag to belong to the active session. One worker
maximizes job length and prevents a neighbour's polls masking an overrun.
The full pre-mix PCM must match the uninstrumented WAV, the entire stream
must match the ordinary CLI, and its suffix must equal the WAV. This tests
the planned work, not the scheduler, even when all load probes are too slow.

`sh checks/session.sh check` compares whole feeds, random pieces and actual
WAV files on 20 short texts. It reports cancellation request to in-flight pull return (not
time to set the flag), with [CPU load probes](KERNELS.md) on both sides.
Only valid brackets count for the 50 ms p95 target. It also samples current
resident memory and live Darwin allocator bytes after warm-up, separately
for full texts, cancellations and closing sessions part way through.

<h1 align="center">
  <img src="assets/readme/hero.webp" width="100%" alt="blood-tts: Your words, read aloud. Ten English voices in one Blood program. Your text stays on your Mac.">
</h1>

<p align="center">
  <strong>Text to speech, written in <a href="https://github.com/anomalyco/blood">Blood</a>.</strong><br />
  Give it English text. Get a WAV file or a stream of speech on a Mac with Apple silicon.<br />
  <a href="https://huggingface.co/KittenML/kitten-tts-2-nano">KittenML</a> made the model, Kitten TTS 2 Nano, and the ten English voices used here. After setup, blood-tts runs offline without Python or an account.
</p>

<p align="center">
  <a href="LICENSE"><img alt="License: Apache 2.0" src="https://img.shields.io/badge/license-Apache%202.0-B8123A?style=flat-square&labelColor=121214"></a>
  <a href="#use-it"><img alt="Written in Blood" src="https://img.shields.io/badge/written%20in-Blood-B8123A?style=flat-square&labelColor=121214"></a>
  <a href="#ten-voices"><img alt="Voices: 10" src="https://img.shields.io/badge/voices-10-B8123A?style=flat-square&labelColor=121214"></a>
  <a href="#get-the-model"><img alt="Connection: none after setup" src="https://img.shields.io/badge/connection-none-B8123A?style=flat-square&labelColor=121214"></a>
</p>

<p align="center">
  <img src="assets/readme/numbers.webp" width="100%" alt="10 English voices. The program is 1.37 MB on the test Mac, separate from the model. WAV and raw PCM are mono, 24 kHz, 16-bit. A session returns up to 100 ms of speech per chunk.">
</p>

<a id="ten-voices"></a>

<br />

<h2 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/readme/heading-voices-dark.webp">
    <img src="assets/readme/heading-voices.webp" width="213" alt="Ten voices">
  </picture>
</h2>

<p align="center">
  <img src="assets/readme/voices.webp" width="100%" alt="Each voice reading ‘The train arrives before noon.’ at normal speed. Eleanor 1.935 s, Martha 1.86 s, Serena 1.915 s, Iris 1.8 s, Grace 1.96 s, Edith 1.855 s, Otis 1.97 s, Vincent 1.86 s, Max 2.46 s, Danny 2.035 s.">
</p>

[Get the model](#get-the-model) once for all ten voices. Eleanor is the default. To switch, pass a name like `--voice Iris`.

<table>
  <tr>
    <td width="50%" valign="top"><strong>Eleanor</strong><br />A somber historian.</td>
    <td width="50%" valign="top"><strong>Martha</strong><br />A weathered radio journalist.</td>
  </tr>
  <tr>
    <td width="50%" valign="top"><strong>Serena</strong><br />A gentle yoga instructor.</td>
    <td width="50%" valign="top"><strong>Iris</strong><br />A hushed museum guide.</td>
  </tr>
  <tr>
    <td width="50%" valign="top"><strong>Grace</strong><br />A soothing nurse.</td>
    <td width="50%" valign="top"><strong>Edith</strong><br />A soft-spoken grandmother.</td>
  </tr>
  <tr>
    <td width="50%" valign="top"><strong>Otis</strong><br />A blues musician with a rumbling voice.</td>
    <td width="50%" valign="top"><strong>Vincent</strong><br />A hushed museum guide.</td>
  </tr>
  <tr>
    <td width="50%" valign="top"><strong>Max</strong><br />An energetic sports announcer.</td>
    <td width="50%" valign="top"><strong>Danny</strong><br />A cheerful podcast host.</td>
  </tr>
</table>

<a id="get-the-model"></a>

<br />

<h2 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/readme/heading-get-dark.webp">
    <img src="assets/readme/heading-get.webp" width="263" alt="Get the model">
  </picture>
</h2>

From the root of this checkout:

```sh
sh tools/get-model.sh
```

This gets seven files from KittenML on Hugging Face (about 80 MB), checks
their SHA-256 sums and adds our English dictionary. The folder is
`models/kitten`. You can give the script another folder as its argument.
For a local copy of the seven files, set `BLOOD_TTS_BASE_URL` to the
absolute path of their folder. A damaged download stops the script. Remove
the named file and run the script again.
Once the program and model are both in place, the second script to run
prepares `speech.pack` automatically if the model folder is writable.

<a id="use-it"></a>

<br />

<h2 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/readme/heading-use-dark.webp">
    <img src="assets/readme/heading-use.webp" width="131" alt="Use it">
  </picture>
</h2>

Put [Blood 0.0.23](https://github.com/anomalyco/blood/releases/tag/v0.0.23)
on your `PATH`. Build the program, see the voices, then make two files:

```sh
sh build.sh
out/blood-tts --version
out/blood-tts --help
out/blood-tts --voices
out/blood-tts -o hello.wav 'Hello there.'
out/blood-tts --voice Iris --speed 1.1 -o train.wav 'The next train leaves at 3:45pm.'
```

Leave out the text to read standard input. Leave out `-o` to get samples
as they are made. This writes the same short greeting without a WAV header:

```sh
printf '%s\n' 'Hello there.' | out/blood-tts > hello.pcm
```

| Option | What it does |
| --- | --- |
| `-o FILE` | Write a complete WAV. Use `-` for a stream of raw samples. Both are mono, 24 kHz, signed 16-bit little-endian. |
| `--voice NAME` | Use a name or full description from `--voices`, ignoring case. The default is Eleanor. |
| `--own-level` | Keep each voice’s original volume instead of [balancing the ten voices](docs/STREAM.md#voice-levels). |
| `--speed X` | From 0.5 to 2. Normal speed is 1. |
| `--threads N` | Limit the number of workers. The default is 8. |
| `--model FOLDER` | Look here instead of `BLOOD_TTS_MODEL` or, if that is unset, `models/kitten` in the current folder. |
| `--prepare` | Save an optional `speech.pack` in the model folder and exit. Later runs use it automatically. Keep the original files. |
| `--clauses N` | Long sentences split at suitable clause marks by default. Use 1 to turn this off, or 2 or 3 to force up to that many parts. |
| `--` | End the options before text that starts with a dash. |

For long sentences the stream starts with an approximate opening and fades
into the full rendering. Choose WAV for the full rendering from the start.
The program buffers the entire WAV in memory before writing it.

Numbers and dates use US readings. Names and words with two readings can
be wrong. See [how it reads](docs/READING.md) and [where pronunciations
differ](docs/PHONEMES.md).

It won't send raw sound to a terminal by default. Exit status is 0 for
success or a closed pipe, 1 for a failure and 2 for wrong use, including
text with nothing to speak. Errors go to standard error.

<a id="in-your-app"></a>

<br />

<h2 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/readme/heading-app-dark.webp">
    <img src="assets/readme/heading-app.webp" width="218" alt="In your app">
  </picture>
</h2>

<p align="center">
  <img src="assets/readme/stream.webp" width="100%" alt="Eleanor saying ‘Hello there.’ in the Blood example. The stream delivers nine chunks of 100 ms and one of 55 ms, or 22,920 samples at 24 kHz.">
</p>

Load the model once. Send text in pieces. Pull up to 100 ms of speech at a
time. Read ahead into a buffer to avoid gaps on a busy Mac. You can cancel
from another thread and start again with the same model.
[The Blood example](examples/speak.blood) writes the greeting, then cancels
a second request. [The library guide](docs/STREAM.md) explains when to pull,
when to wait for more text and who owns the samples.

```sh
sh build.sh examples
out/speak > speak.pcm
```

<a id="checks"></a>

<details>
<summary><strong>Checks</strong></summary>

The suites in `checks/` use the development files in `BLOOD_TTS_LAB`,
including stored KittenML outputs. These files are not needed to build
blood-tts or generate speech.

</details>

## Licence

Apache License 2.0. See [LICENSE](LICENSE), [NOTICE](NOTICE) and
[third-party notices](THIRD-PARTY.md) for the model, reading rules,
pronunciation data and Blood's standard library. [Origin](docs/ORIGIN.md)
records what we built each part from.

README artwork adapted from [blood-stt](https://github.com/forktheseguys/blood-stt)
(© 2026 The blood-stt authors, Apache 2.0).

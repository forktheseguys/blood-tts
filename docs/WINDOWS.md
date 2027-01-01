# Can a short decode sound like the full one?

Run `tools/early_sound.py -o study.json` with the LAB Python. The [data](early-sound.json) give every comparison, sentence and token sequence. KittenML's English frontend produced 31, 104 and 299 tokens. Eleanor, Iris, Martha, Max and Otis spoke each sentence at speed 1 on the CPU using KittenML's float32 PyTorch weights. The full outputs span 170–230, 482–580 and 1,208–1,430 coarse frames, respectively (12.5 ms each).

Capture the full generator input and pitch. Join their first window to evenly spaced excerpts from the rest, including the first and last possible excerpt. Decode **once** so all windows share normalization. Ignore the probe audio. The probes can overlap on short inputs: this is a quality control, not a way to save work there. Reset PyTorch's seed to 2718 for each full and joined run. Different shapes can still change noise.

Score from the first full-output sample above 1% of its peak to four frames before the splice. The last 50 ms allow room for a guard and fade. A 1,024-sample Hann transform every 240 samples feeds 80 triangular mel bands from 0 to 12 kHz. Average absolute differences of log power in dB, flooring both at 80 dB below the full segment's strongest band. Level is the signed RMS difference on the same interval.

| Prefix + probes (frames) | Cases | Median mel dB | Worst mel dB | Level dB | Least speech left (ms) |
|---|---:|---:|---:|---:|---:|
| 64 + 8×16 | 15 | 1.43 | 3.04 | -0.82 to +1.07 | 229 |
| 64 + 12×16 | 15 | 0.97 | 2.57 | -0.66 to +0.73 | 229 |
| 96 + 12×16 | 15 | 1.11 | 2.08 | -0.57 to +0.32 | 629 |
| 128 + 12×16 | 15 | 1.10 | 1.77 | -1.73 to +0.86 | 1029 |

See [the streaming guide](STREAM.md) for the windows used in blood-tts.

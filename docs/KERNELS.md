# CPU kernels on Apple M1

These measurements predate later optimizations.

One multiply-add counts once. These are isolated kernel rates, not a
measurement of speech synthesis. [Raw runs](kernels.json) include both
calibration times, elapsed nanoseconds, useful MACs and output checksums.

<!-- rates -->
Calibration: **not judged**. 0 valid, 28 not judged. Best 16.289500 ms; cutoff 18.732925 ms.

| Shape | 1 thread (GMAC/s) | 4 threads (GMAC/s) |
|---|---:|---:|
| 48x11/d1 | 3.25 | 6.52 |
| 48x11/d3 | 3.82 | 4.35 |
| 48x11/d5 | 2.61 | 8.03 |
| 768x2048 | 2.00 | 7.13 |
| 768x768 | 3.64 | 5.33 |

| 3 s of speech | 1 thread (ms) | 4 threads (ms) |
|---|---:|---:|
| ALBERT | 1271.50 | 505.59 |
| Other text, prosody, coarse | 247.00 | 168.71 |
| 800 Hz generator | 571.71 | 304.82 |
| 4,800 Hz generator | 1143.43 | 609.65 |
| Predicted compute (not judged) | 3233.65 | 1588.78 |

This is an illustration under load only.
The highest single four-job reading across all shapes was 50.93 GMAC/s; it is not a calibrated peak.
<!-- end -->

## How to read the estimate

Run `sh checks/kernels.sh check` to build `app.bench.main`, bracket it with
[parallel CPU load probes](../tools/calibrate.py), check the
ten outputs and verify this table against the saved runs. No speed gate.
The cutoff is 115% of the best probe including the previous best for this
machine. A slow probe on either side excludes the run. Rates are medians
of valid runs; when **none** qualify we show total work / total time
across the busy runs instead and make no claim about unloaded performance.

Each timed call follows one warm-up, includes result allocation and task
dispatch, and excludes packing and checksum. The input is 4,800 time rows
of 48 channels, stride 1, same padding and 11 taps (out-of-range taps
excluded from the count); products have 48 rows of 768 inputs. We request
one or four disjoint jobs from Blood's worker pool, not core affinity.

The estimate multiplies the planning costs per second of speech by three,
then divides by the measured rates. ALBERT (1.05 billion MAC/s of speech)
uses the two feed-forward products, priced at the wide rate, and four
attention projections at the square rate, weighted by MACs (4:3). Other
text, prosody and coarse work (0.30) uses the square rate. Both generator
levels (0.60 and 1.20) use equal work at each of the three dilations;
the 48-channel test is a proxy even at 800 Hz. No model load, activation,
normalization or output costs are added.

## Calling convention and accuracy

Use `voice.net` with `std.tasks.PoolTasks` at the entry point. These are
inner loops on validated model dimensions, not model-file readers. Use
positive sizes, strides, dilations, thread counts and epsilons. Inputs
and outputs are flat f32 arrays, time first. All weights use the layouts
in [MODEL.md](MODEL.md). Join weight_g and weight_v with `join_weights`
before packing. A zero row stays zero. No measured reason to lose precision
to f16 here.

- Pack once with `Filter.new(w, bias, inputs, kernel)` for `linear` (K=1)
  and `conv`, or `Filter.transposed` for `transpose`. Empty bias means zero.
  The inner tile accumulates four times by sixteen channels with f32x4
  FMAs. Boundary rows, incomplete tiles and transposed gathers visit taps
  then input channels in the same order. `depthwise_transpose` uses raw
  weights, one kernel per channel. Output padding extends the right edge.
- `lstm` takes the two packed linears (including both biases) for one
  direction; concatenate the two results per time step. Layer and instance
  norms take both scale and offset or two empty slices. Statistics use f64
  and a split mean; instance statistics cover all rows, never one job.
- Four-lane math: `exp4` tested on −88…88 (below −87.33 flushed to zero),
  `tanh4`, `sigmoid4`, `gelu4` (erf) and `gelu_new4` (tanh form) on
  −88…88. `sin4`, `cos4` in radians through ±10 million including unwrapped
  source phases, then scalar Blood reduction. `atan24(y,x)` takes finite
  spectrum pairs (axes and quadrants, magnitudes up to 10 million), with
  zero imaginary on the negative axis giving +π. `softmax` operates in
  place, subtracting each row maximum; tests use spreads up to 256 and
  widths up to 512. The double reference tolerance is 1e−6 absolute or
  relative, whichever is larger. Product tests bound absolute differences
  by 1e−5 times summed absolute terms including any bias.
- `sh checks/kernels.sh tests` runs scalar cross-checks and compares f32
  bits across requested job counts 1, 2, 4 and 8. Four-lane functions
  carry no scheduling state. Parallel work splits output rows, not dot
  products or moments.

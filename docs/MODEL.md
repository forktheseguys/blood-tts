# Kitten TTS 2 Nano, English: inference specification

KittenML's `kitten_tts_2_nano_en` at `0843ae614780b04e4260c91b601e374c4b81250d`.
The product uses the float32 checkpoint. The int8 ONNX model is **not**
that checkpoint rounded to eight bits: it was distilled. Compare each
engine with its own weights, never the two voices sample for sample.
See `tools/oracle/README.md` for the two sets of traces.

## Conventions and inputs

One utterance; omit the batch of one below. Rows are in time order; a
shape `L × C` means L vectors of C channels. Float32 throughout except
for indices, counts and the noted phase accumulator. No dropout, running
statistics, masks on valid tokens, or other training steps. Names in
backticks are tensor prefixes or fixture fields.

* Read `vocab.json` by Unicode code point. Keep known IDs, discard
  unknowns. The project front end folds parentheses to comma before
  lookup. KittenML's `_tokens` checks membership first (the supplied
  vocabulary actually includes parentheses); none occur in these traces.
  Prepend 0 and append **10, 0**, even after punctuation. Count those
  three in T, maximum 512. The zeros participate in attention and LSTMs.
* `voices_en.npz` has one 510 × 256 matrix per voice. Row `min(T−1,509)`
  gives `style`; columns 0…127 are **a** (acoustic), 128…255 **p**
  (prosodic). No interpolation. Speed is one positive scalar (1 normal).
* `D` = sum of integer durations; `H = 2D`; `N = 300H` samples at
  24,000 Hz; `M = 60H+1` spectrum frames. Durations are at 40 Hz, F0,
  energy and the coarse decoder at 80 Hz, generator levels at 800 and
  4,800 Hz. No end trimming or volume normalization inside this network.

## Operators

* Linear A→B: `x Wᵀ + bias`, weight `[B,A]`, bias `[B]`. Concatenation
  is in the given channel order. Leaky(r) = x for x≥0 else r·x.
* Conv A→B, kernel K, stride S, dilation d, pad P: output `[t,o]` is
  bias[o] plus the sum of `W[o,i,k] x[tS−P+kd,i]` over input channels
  and `k=0…K−1`. Zero outside the input. Length
  `floor((L+2P−d(K−1)−1)/S)+1`. Unless specified, S=d=1 and
  `P=d(K−1)/2` on each side. All learned convs have bias except the
  residual 1×1 projections. No implicit activation.
* Transposed conv A→B stores `[A,B/groups,K]`. Start with output bias,
  scatter each input `[t,i]` through `W[i,o,k]` to `tS−P+k` in the same
  group, discarding out-of-range destinations. Length
  `(L−1)S−2P+K+output_padding`; extra length on the **right**. Groups=1,
  output padding=0 unless noted; depthwise means one group per channel.
* For any `weight_g`, `weight_v` pair, form `W[r] = v[r] * g[r] / ||v[r]||₂`
  over **all axes after the first**. Thus r is an input channel for a
  transposed conv. Otherwise use `weight` directly. No weight norm on bias.
* Normalize by subtracting the mean and dividing by `sqrt(variance+eps)`;
  variance is mean squared centered value (divide by count, not count−1).
  Layer norm (LN) works across channels independently per row; instance
  norm (IN) across **all** time rows independently per channel. Default
  eps=1e−5. Affine norms then multiply by learned per-channel scale and
  add learned offset. Each adaptive norm has its own `fc` linear
  128→2C of the indicated style, split first C as γ and last C as β;
  return `(1+γ) * normalized + β`, after any learned norm affine.
* Every bidirectional LSTM has one layer and 128 units each way. Start
  h,c at zero at each end. At each step sum the input and recurrent
  linears including **both** biases (`weight_ih_l0` [512,A],
  `weight_hh_l0` [512,128], `bias_ih_l0`, `bias_hh_l0`, suffix `_reverse`
  for the backward pass). Split in order i,f,g,o into 128 each.
  `c = sigmoid(f)*c + sigmoid(i)*tanh(g)`; `h = sigmoid(o)*tanh(c)`.
  Concatenate forward then backward h at the same original time, giving
  256 columns. No peepholes, clipping, or extra forget bias.

## Token networks

**Text encoder** (`text_encoder`). Lookup `embedding` [178,256]. Run
`cnn.0`, `.1`, `.2` in order, each `.0` conv 256→256 K5 P2, `.1` LN
with learned `gamma,beta`, then Leaky(0.2). Feed `lstm` (A=256).
Its output `text` is T × 256. There is no time shift.

**ALBERT** (`bert`). For row t, add `embeddings.word_embeddings` [178,128]
at the token ID, `token_type_embeddings` [2,128] at 0 and
`position_embeddings` [512,128] at t starting at zero. Apply
`embeddings.LayerNorm` and `encoder.embedding_hidden_mapping_in` 128→768.
All ALBERT LNs are affine with eps=1e−12. Repeat the **same**
`encoder.albert_layer_groups.0.albert_layers.0` block 12 times:

1. `attention.query`, `.key`, `.value` are separate 768→768 linears.
   Split each into 12 contiguous heads of width 64. Each query attends
   to **every** key. Compute row softmax of `Q Kᵀ / 8` (subtract row max
   before exp, divide by row sum) and multiply by V. The graph scales
   both Q and K by `sqrt(1/8)` before the dot. Rejoin heads in order.
2. `attention.dense` 768→768, add the block input, `attention.LayerNorm`.
3. `ffn` 768→2048, `gelu_new(x) = 0.5x(1+tanh(sqrt(2/π)(x+0.044715x³)))`,
   `ffn_output` 2048→768. Add step 2's result and apply
   `full_layer_layer_norm`.

The last rows are `albert` T × 768. Ignore `bert.pooler` entirely.
`bert_encoder` is a separate linear 768→256, no activation.

**Duration encoder** (`predictor.text_encoder.lstms`). Append p to each
projected row. Blocks 0,2,4 are bidirectional LSTMs A=384. Each is
followed by the next odd block 1,3,5: LN of the 256 outputs **without**
learned affine, adapt with p and append p again. Final `prosody` T × 384.

**Duration head** (`predictor`). Run `lstm` A=384 on `prosody`, then
`duration_proj.linear_layer` 256→50. Per token sum 50 independent
sigmoids, divide by speed (`unrounded`), round nearest, **ties to even**,
clamp to ≥1 and convert to integer (`durations`). Independently repeat
rows of `text` and `prosody` this many times in order, giving D × 256
and D × 384. Do not repeat the head LSTM outputs. An equivalent graph
index for frame t counts cumulative durations ≤ t.

## Frame networks

The residual block below, R(A→B), preserves length unless marked ↑.
Its `norm1` uses C=A, `norm2` C=B. Both are adaptive IN. In the predictor
there is no other affine; in the decoder **including the generator**
apply `.norm.weight` and `.norm.bias` before the style affine.

* Main path: `norm1`, Leaky(0.2), then only for ↑ a depthwise transposed
  `pool` A→A K3 S2 P1 output_padding=1. Apply `conv1` A→B K3 P1,
  `norm2`, Leaky(0.2), `conv2` B→B K3 P1.
* Skip: for ↑ repeat every input row twice (nearest, index floor(t/2)).
  If A≠B project with biasless `conv1x1` A→B K1. Add main and skip,
  multiply by `1/sqrt(2)`. No post-activation.

**F0 and energy.** `predictor.shared` is a bidirectional LSTM A=384 on
expanded prosody. Split its D × 256 output into two independent paths
(each receives **all** channels), `predictor.F0` and `predictor.N`,
both using p. Blocks `.0,.1,.2` are R(256→256), R(256→128)↑,
R(128→128). Separate `F0_proj` and `N_proj` K1 convs 128→1 produce
`f0` and `energy`, H values each. No exp, clipping, or voicing transform.

**Coarse decoder** (`decoder`, use a from here on). `F0_conv`, `N_conv`
are independent 1→1 K3 S2 P1 convs on the two curves. Keep these D-row
results F,E. On `[expanded text,F,E]` run `encode` R(258→192). In
parallel `asr_res.0` is a K1 256→64 conv on expanded text, giving U.
For **each** `decode.0` through `decode.3`, concatenate `[previous,U,F,E]`
and run R(258→192); only `.3` has ↑. Output `coarse` H × 192.

## Harmonic source and analysis spectrum

`decoder.generator.m_source` takes the **original** H F0 values in Hz.
The following order matters; small phase changes accumulate.

1. For h=1…9 (fundamental first), compute `u[t,h] = frac(f0[t]*h/24000)`
   with `frac(x)=x−floor(x)`, including unvoiced rows. The Torch model
   first repeats F0 300 times by nearest neighbor, computes these fractions,
   adds random offsets (fundamental zero) **only at sample 0**, then
   linearly downsamples by 300 with half-pixel centers. Downsample row t
   reads samples `300t+149` and `300t+150`, so the offset does not survive.
   The graph computes u directly on H rows. The fixtures supply nine zero
   offsets to Torch and use the graph's fixed start.
2. Per harmonic take an **inclusive** cumulative sum over t. In this
   graph `Cast → CumSum → Cast` accumulates in float64 then rounds each
   prefix to float32. In f32 multiply by `6.2831855` and then by 300.
   Call the result P. Never wrap P or reset phase at an unvoiced gap.
3. At sample s=0…N−1, `x=max(0,(s+0.5)*float32(1/300)−0.5)`, `i=floor(x)`,
   `j=min(i+1,H−1)`, `b=x−i`. Use `sin((1−b)P[i]+bP[j])` per harmonic.
   This is linear upsampling by 300 with **replicate** edges, not reflect.
4. Voiced iff `f0[floor(s/300)] > 10`. For each channel use `0.1*sin +
   0.003*z` if voiced, else `(0.1/3)*z`, with independent unit normal z
   from `noise[s,h−1]`. `l_linear` 9→1 with bias then tanh gives `source`
   length N. Torch also draws a one-channel noise return that is never used.

With recorded noise we use all nine values as above. With seeded noise we
sample the noise contribution after the linear projection: one standard
normal times the Euclidean length of the nine weights times the voiced or
unvoiced gain. This has the same distribution, not the same random draws.
Each 300-sample frame gets a separate seed in time order; scheduling doesn't
change which noise goes where. The phase prefix still spans all frames.

**STFT.** Periodic Hann `w[n]=0.5−0.5 cos(2πn/20)` for n=0…19. Center
by **reflect** padding 10 samples each end: `x[−r]=x[r]`,
`x[N−1+r]=x[N−1−r]` for r=1…10, *not* repeating the endpoint. Both
actual ONNX Pad nodes use reflect; the optional KittenML `CustomSTFT`
class defaults to replicate (constant endpoint) but is not this export
or the default Torch runtime. For m=0…M−1 and k=0…10 compute

```
R[m,k] = Σₙ x[5m+n−10] w[n] cos(2πkn/20)
I[m,k] = Σₙ x[5m+n−10] w[n] (−sin(2πkn/20))
```

Imaginary DC and Nyquist are exactly zero. Store `spectrum` M × 22:
first the eleven `sqrt(R²+I²)`, then eleven `atan2(I,R)` radians; negative
real with zero imaginary uses **+π**. The graph implements the transform
by stride-5 conv `stft.w_fwd`, and quadrant correction of `atan(I/R)`
(add π when R<0 and I>0, subtract π when R<0 and I<0, override the zero
imaginary case). The Torch runtime uses complex STFT and angle. Tiny
bins can switch sides of the phase discontinuity without a large change
in the complex spectrum.

## Generator and synthesis spectrum

Under `decoder.generator`, define S(C,K) on a length-preserving stream.
Run three **sequential** iterations j=0,1,2. Starting with x, do:

1. `adain1.j` adaptive IN with learned norm affine and a; Snake with
   per-channel `alpha1.j`: `v + sin(αv)² / α`; then `convs1.j` C→C K
   with dilation `[1,3,5][j]`, pad `d(K−1)/2`.
2. `adain2.j`, Snake with `alpha2.j`, `convs2.j` C→C K with dilation 1,
   pad `(K−1)/2`. Add original x, **no** √2 scaling, for the next iteration.

For each level l, use these independent paths:

| l | main: Leaky(0.1) then `ups.l` transposed conv | `noise_convs.l` on the same M × 22 spectrum → `noise_res.l` | output |
|---|---|---|---|
| 0 | coarse, 192→96 K20 S10 P5 | 22→96 K12 S6 P3 → S(96,7) | `gen0` 10H × 96 |
| 1 | gen0, 96→48 K12 S6 P3 | 22→48 K1 S1 P0 → S(48,11) | `gen1` M × 48 |

Only at level 1, **prepend row 1** of the upsampled main signal (left
reflect pad 1, right 0) to get 60H+1 rows. At each level sum main and
noise paths. Send this sum in parallel through `resblocks.2l` and
`resblocks.(2l+1)`, both S(C,3) with independent weights. Their **mean**
is the recorded level output. Apply Leaky(**0.01**) to gen1, then
`conv_post` 48→22 K7 P3. Exponentiate channels 0…10 for magnitude;
**sine** of channels 11…21 gives phase in radians, not directly the
imaginary part. Set `R=mag*cos(phase)`, `I=mag*sin(phase)`.

**Inverse STFT.** Start signal and window envelope arrays of length
`5(M−1)+20` at zero. For each frame m and n=0…19, let `θₖ=2πkn/20`,
`a₀=a₁₀=1`, other `aₖ=2`. At destination `q=5m+n` accumulate:

```
signal[q]   += w[n]/20 * Σₖ aₖ (R[m,k] cos(θₖ) − I[m,k] sin(θₖ))
envelope[q] += w[n]²
```

Ignore imaginary DC and Nyquist. Drop **10 at both ends** of both arrays,
then divide signal by envelope samplewise, with no added epsilon. Result
`waveform` is exactly N raw mono samples. This is Torch complex ISTFT;
the graph implements the two overlap-adds as stride-5 transposed convs
`stft.w_inv` on `[R,I]` and `stft.w_env` on ones. Don't substitute a
constant denominator at the edges.

## BART for unknown words

Use `g2p/g2p_bart_en_us` (separate config and weights). Keep case. Split
a word into consecutive pieces of ≤62 characters. In each piece map
characters to their indices ≥4 in `grapheme_chars`, surround by BOS 1,
EOS 2 (PAD 0, unknown 3; only supported spelling characters enter this
model). Use one encoder and one decoder layer, 128 wide, no dropout.

* Both sides: token row from `model.shared.weight` [63,128] **without**
  scaling plus learned `embed_positions.weight` [66,128] at position
  `t+2` starting t=0. Affine `layernorm_embedding` (all BART LN eps 1e−5).
* Each attention is one head: `q_proj,k_proj,v_proj` 128→128, row
  softmax of `QKᵀ/sqrt(128)` times V, `out_proj` 128→128. Add query-side
  input and apply that attention's affine `_layer_norm` (post-norm).
  Encoder `layers.0.self_attn` sees its full piece. Decoder
  `layers.0.self_attn` sees the decoder prefix up to and including the
  query, then `encoder_attn` uses its result for Q and the finished
  encoder rows for K,V, unmasked.
* Each layer ends with `fc1` 128→1024, exact GELU
  `x(1+erf(x/sqrt(2)))/2`, `fc2` 1024→128, add the input of `fc1` and
  apply affine `final_layer_norm`. No further stack norm.
* Start decoder with 1. Dot its last output with all shared embedding
  rows, add `final_logits_bias` [1,63], append the largest logit index
  (first on a tie); stop at 2 or force 2 at total length 64. Map only
  indices ≥4 present in `phoneme_chars`, concatenate pieces, replace
  `ɾ` with `T` and `ʔ` with `t`. This is the fallback's direct result,
  not a dictionary lookup.

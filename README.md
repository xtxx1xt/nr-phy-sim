# nr-phy-sim

A 5G NR physical-layer link-level simulator written to 3GPP TS 38.211 / 38.212 / 38.214 / TR 38.901, with
spatial multiplexing up to 4×4 and digital mitigation of RF impairments on the roadmap. Every block is validated
against closed-form theory, an independent reference implementation, or its own statistical definition,
and all of it is reproducible with one command.

```
TX:  bits → CRC, segmentation, LDPC, rate matching (38.212) → QAM (38.211 §5.1) → resource grid + DM-RS (§7.4.1.1) → CP-OFDM (§5.3.1)
                                                                                                                                 ↓
                                                                       TDL-A / TDL-C fading, Jakes Doppler (38.901 §7.7.2)
                                                                                                                                 ↓  + AWGN
RX:  bits ← CRC checks ← layered LDPC decoder ← rate recovery ← soft LLR demapper ← ZF / MMSE / K-best ← LS / LMMSE estimation ← OFDM demod.

Sync: PSS search over time and frequency → CFO from the cyclic prefix → integer CFO → fine timing → SSS → CFO removed, FFT window placed
      → OFDM demodulation → CFO left, from the DM-RS → removed → second OFDM demodulation → receiver above
```

## Key results

| Check | Result |
|---|---|
| 38.211 QAM mapping, all 340 labels of QPSK–256QAM | exact match to the spec formulas |
| Uncoded BER in AWGN vs. exact theory (Cho & Yoon 2002), 34 points | worst gap **0.05 dB** |
| Full PDSCH slot (DM-RS + data) through CP-OFDM in AWGN, 33 points | worst gap **0.06 dB** |
| OFDM loopback without noise, mu = 0..2, up to 273 RB | EVM below −250 dB (numerically exact) |
| CP lengths and slot timing, mu = 0..4 | every subframe exactly 1 ms in samples |
| Gold sequence (38.211 §5.2.1) | matches an independent bit-by-bit implementation |
| TDL-A / TDL-C tables (38.901 Tables 7.7.2-1, 7.7.2-3) | rms delay spread 1.0000, as normalised in the spec |
| Tap-gain time correlation vs. Jakes J0(2π f_D τ) | max error 0.017 |
| Frequency correlation of H vs. Fourier transform of the PDP | max error 0.012 |
| Deep-fade tail P(\|H\|² < x) vs. Rayleigh, x = 0.001 … 1, 10⁵ draws | within 2.1 standard deviations |
| Static channel within the CP, ideal CSI | Y = H·X to −274 dB |
| OFDM in TDL-C fading, ideal CSI: measured vs. expected BER for the drawn channels | worst gap **0.08 dB** |
| LS estimate at the DM-RS vs. theory −SNR − 3 dB (3 dB DM-RS boost), 0–35 dB | within **0.03 dB** |
| LMMSE whose prior is the true covariance: measured vs. predicted MSE | within 8 % at 0, 15, 30 dB |
| Practical LMMSE (exponential PDP, DS and f_D known) vs. ideal CSI, 16QAM, BER 10⁻² | **0.09 dB** at 3 km/h, 1.4 dB at 160 km/h |
| Best LS vs. ideal CSI, same conditions | 0.65 dB at 3 km/h, 2.7 dB at 160 km/h |
| LDPC encoder, BG1 and BG2, all 51 lifting sizes | H·c = 0; equal to an independent GF(2) solve of H |
| Rate matching vs. the 38.212 §5.4.2 procedure, rv 0–3, Q_m 1–8, with repetition | bit-exact |
| CRC24A/B/C, 16, 11, 6 vs. bit-by-bit long division and the published check values | exact |
| Segmentation, E_r split, concatenation vs. the 38.212 §5.2.2 / §5.4.2.1 loops | exact |
| BP check node vs. the exact a-posteriori LLR of a parity check (enumeration) | within 10⁻⁹ |
| Layered BP, K' = 1024, R = 1/3, 1/2, 2/3, QPSK: gap to the finite-blocklength limit at BLER 10⁻² | **0.57–0.62 dB** |
| C++ min-sum core vs. the NumPy and plain Python decoders: LLRs, bits, iterations, all 51 lifting sizes | **bit-identical** |
| C++ min-sum core on one CPU core, K' = 120 to 8448 | **5.6–8.5 times as fast as NumPy** at its best batch, 220–350 times plain Python (cloud Xeon); 4.6–11 and 250–520 times on an Intel Mac |
| Fixed-point min-sum with 6-bit LLRs vs. floating point, same iterations (5, 10, 20), R = 1/3, 1/2, 2/3, BLER 0.1 and 0.01 | within **0.04 dB** (5 bits, offset rule: 0.08 dB) |
| Offset min-sum (β = 0.5) vs. BP, same code words | 0.07–0.25 dB (plain min-sum: 1.0 dB at R = 1/2) |
| CRC24A + LDPC + RV0 rate matching vs. NVIDIA Sionna 2.2.1, 15 configurations, both base graphs | bit-exact |
| BLER vs. Sionna, same configuration, R = 1/3, 1/2, 2/3 × BP, offset, normalised min-sum: Eb/N0 at BLER 0.1 | within **0.004 dB** |
| Full DL-SCH chain, 1 to 5 code blocks: gap to the finite-blocklength limit at BLER 0.1 | **0.47 dB** (BG1, R = 1/2), 0.60 dB (BG2, R = 1/4) |
| BG2 vs. BG1 at K' = 2048, BLER 10⁻² | BG2 0.46 dB better at R = 1/4, equal within 0.07 dB for R = 1/3 to 3/4, 0.13 dB worse at R = 5/6 |
| Transport block BLER vs. 1 − (1 − BLER_CB)^C, 16 points | within 0.8 standard deviations |
| Coded PDSCH over OFDM and TDL-C, ideal CSI: gap to the limit for the channels drawn at BLER 0.1 | **0.5–0.6 dB** at 10, 100 and 300 ns delay spread |
| Coded PDSCH, practical LMMSE vs. ideal CSI at BLER 0.1 | 0.02 / 0.10 / 0.23 dB at 10 / 100 / 300 ns (LS: 0.75–0.81 dB) |
| ZF, 2×2 and 4×4, three correlation levels: measured vs. expected BER for the channels drawn, every point with at least 2000 errors | within **0.09 dB** |
| Square ZF without correlation vs. the closed form (one Rayleigh link at SNR / N_t), 10⁵ channel matrices | within 6 % in BER |
| 3GPP 4×4 correlation matrices, medium and high, 4 digits | positive semi-definite with a = 0.00012, not with 0.00011: the constant of the specification |
| MMSE vs. ZF at BER 10⁻², uncoded QPSK, low correlation | **1.8 dB** better at 2×2, **4.5 dB** at 4×4 |
| K-best with K at its maximum vs. exhaustive maximum likelihood (QPSK 4×4, 16QAM and 64QAM 2×2), LLRs | within 10⁻⁹ |
| K-best vs. NVIDIA Sionna's detector with the same column order, LLRs, K = 4 to 256 | within 10⁻⁹ |
| K-best (K = 16) vs. MMSE, 16QAM, 4×4, low correlation, transport block BLER 0.1 | **2.6 dB** better at R = 0.64, 0.7 dB at R = 0.48 |
| PSS and SSS of all 1008 cell identities vs. py3gpp | exact |
| PSS timing in AWGN vs. the Cramér-Rao bound, 0 to 10 dB | RMS error within **5 %** of the bound (0.27 samples = 9 ns at 0 dB) |
| CFO from the cyclic prefix in AWGN vs. theory, 0 to 10 dB | RMS error within 8 % (853 Hz at 0 dB, 225 Hz at 10 dB) |
| Inter-carrier interference of a CFO vs. 1 − sinc²(ε), ε = 0.005 to 0.5, flat channel and TDL-C | power within **0.05 dB** |
| SNR loss from this interference alone at BLER 0.1 vs. the finite-blocklength limit, 16QAM and 64QAM | within 0.2 dB |
| Residual CFO of 350 Hz (0.1 ppm at 3.5 GHz), coded 16QAM / 64QAM at BLER 0.1, TDL-C, 3 km/h | costs **4.7 / 7.9 dB**; DM-RS tracking recovers all of it |
| Whole link from unknown time, cell and CFO (±75 kHz) vs. perfect synchronisation, BLER 0.1 | within **0.1 dB**; without DM-RS tracking 2.1 / 3.7 dB worse at 100 / 300 ns |
| MCS Table 1 and 10,431 transport block sizes of 38.214 vs. py3gpp | exact |
| All 29 MCS in AWGN, 51 RB, BLER 0.1: gap to the finite-blocklength limit | **0.58–1.30 dB** |
| Throughput with the best of 29 MCS in AWGN vs. log2(1 + SNR), 0.6 to 4.5 bits per RE | 2.2 dB on average (1.3–3.1) |
| Link adaptation in TDL-C, MCS chosen for every slot, LMMSE: gap to the ergodic capacity, same range | **3.4 dB** on average (2.8–4.5) |
| One MCS per average SNR, best of six: gap to the best fixed rate an ideal code could use / to the ergodic capacity | **3.2 dB** / 7.9 dB on average |

## 1. Modulation and the AWGN baseline

QPSK to 256QAM per 38.211 §5.1, with max-log and log-MAP soft demapping. The 38.211 mapping is
separable (even bits set I, odd bits set Q), so the demapper works per axis: exact, not an
approximation, and O(√M) instead of O(M) per symbol.

![Uncoded QAM BER](docs/figures/ber_awgn.png)

## 2. NR waveform: numerology, DM-RS, CP-OFDM

30 kHz subcarrier spacing, 51 RB (a 20 MHz channel), FFT 1024 at 30.72 MHz, CP lengths per symbol
from 38.211 §5.3.1 (the first symbol of every 0.5 ms is 16 samples longer). PDSCH DM-RS
configuration type 1 on symbols 2 and 11, ports 1000–1003 with their orthogonal cover codes.

![PDSCH resource grid](docs/figures/resource_grid.png)

With two CDM groups without data the odd subcarriers of DM-RS symbols stay empty and the DM-RS is
boosted by 3 dB (38.214 Table 4.1-1); with one group they carry data.

The FFT is unitary, so noise of variance N0 per time sample is N0 per resource element. With an
ideal channel the whole slot must therefore reproduce the single-carrier theory, which it does:

![PDSCH over OFDM in AWGN](docs/figures/ber_ofdm_awgn.png)

## 3. Fading channel

TDL-A and TDL-C from TR 38.901 §7.7.2, delays scaled to a chosen rms delay spread (§7.7.3), every
tap Rayleigh with a Jakes Doppler spectrum (sum of sinusoids), fractional delays as windowed-sinc
filters, applied as a time-varying convolution. The channel reproduces its definition: power-delay
profile, Jakes time correlation, and a frequency correlation equal to the Fourier transform of the
PDP, whose 0.5 point is the coherence bandwidth (about 5.5 MHz for TDL-C at 100 ns).

![TDL power-delay profiles](docs/figures/tdl_pdp.png)
![Time correlation](docs/figures/tdl_time_correlation.png)
![Frequency correlation](docs/figures/tdl_frequency_correlation.png)
![One channel realisation](docs/figures/tdl_channel_time_frequency.png)

With ideal CSI and a one-tap equaliser every resource element sees flat Rayleigh fading, so the BER
follows the Rayleigh average (solid) rather than the AWGN curve (dashed): one decade per 10 dB, not a
waterfall, because errors come from deep fades (P(|h|² < 1/SNR) ≈ 1/SNR).

![BER in TDL-C fading](docs/figures/ber_ofdm_fading.png)

**Validating a fading link without simulating for hours.** A slot holds only 3–4 independent fades
(coherence bandwidth ~5 MHz against an 18 MHz signal), and at high SNR the errors come from rare
deep fades, so the simulated curve settles on the Rayleigh curve only slowly (±0.7 dB after 600 slots
per point). Each trial therefore also computes the bit errors *expected* for the channel it drew,
Σ m·P_b,AWGN(|H|² E_b/N_0). Measured and expected errors share the channel draws, so their difference
carries only the noise randomness: they agree within 0.08 dB at every point. The fading statistics
themselves, deep-fade tail included, are checked separately with 10⁵ channel draws.

## 4. Channel estimation from DM-RS

- **LS**: H = Y / X at the pilots, linear interpolation across subcarriers, then nearest, average
  or linear in time.
- **LMMSE**: W = R_ap (R_pp + σ²I)⁻¹ across subcarriers from an assumed power-delay profile, then a
  Wiener filter across symbols from an assumed Doppler (Jakes). Priors: exponential PDP (practical:
  two numbers, rms delay spread and Doppler), flat PDP over the CP (worst-case design), or the exact
  TDL taps (a *genie* upper bound no real receiver has).

All receivers run on the same slots, channels and noise, so the curves differ only by algorithm.

![BER with estimated channel](docs/figures/ber_channel_estimation.png)
![Channel estimate NMSE](docs/figures/nmse_channel_estimation.png)

- **Slow channel:** estimation is noise-limited. Averaging the two DM-RS symbols halves the noise,
  so it is the best LS (0.65 dB from ideal CSI); the LS error at the pilots sits on −SNR − 3 dB.
- **Fast channel:** the channel changes within the slot. Averaging and nearest-symbol copying
  produce 5–7 % error floors; linear interpolation tracks it. At high SNR even the pilots stop
  improving: Doppler-induced inter-carrier interference adds about −40 dB of error.
- **LMMSE** settles that noise-versus-tracking trade-off from the channel statistics: 0.09 dB from
  ideal CSI at 3 km/h, 10–12 dB lower NMSE than the best LS.
- The **genie** prior is brittle: scaled to a wrong delay spread its taps miss the channel's energy
  and its NMSE collapses to about 0 dB. Practical priors must be smooth.
- The **worst-case** prior (flat over the CP, 500 Hz) is robust in frequency, but on a 3 km/h
  channel its Jakes time weights do not sum to one, leaving a −26 dB bias floor (0.3 dB of BER).
- For one stream, **MMSE equalisation** after removing its bias equals ZF (same SINR); they differ
  with MIMO.

**When the LMMSE assumptions are wrong** (same channel, practical LMMSE with wrong numbers):

![LMMSE mismatch, NMSE](docs/figures/nmse_lmmse_mismatch.png)
![LMMSE mismatch, BER](docs/figures/ber_lmmse_mismatch.png)

- **Delay spread is safe to over-assume.** Assuming 10 or 30 ns for a 100 ns channel cuts off real
  channel energy and leaves an error floor; assuming 300 or 1000 ns only costs 0.2 and 0.5 dB.
- **Doppler is not.** Under-assuming averages a changing channel (8 dB lost at 10 Hz vs. 500 Hz);
  over-assuming (1000 Hz) makes the two DM-RS symbols look almost uncorrelated, so the time weights
  shrink the estimate between them (3.1 dB lost). With two DM-RS symbols per slot, Doppler has to be
  estimated, not guessed generously.

## 5. Channel coding: 5G NR LDPC

**Code.** Base graph 1 (38.212 Table 5.3.2-2, 46 × 68, 316 shifts per set) and base graph 2
(Table 5.3.2-3, 42 × 52, 197 shifts), lifted by Z_c from Table 5.3.2-1, selected per §5.2.2 (K_b = 22
for BG1, 6/8/9/10 for BG2, smallest Z_c with K_b·Z_c ≥ K'). The
encoder uses the dual-diagonal core: summing base rows 0–3 cancels the core columns and leaves one
circulant for the first parity block, the other three follow row by row, and each extension row
defines one more parity block. Filler bits are zeros the decoder knows; the first 2 Z_c systematic
bits are punctured.

**Rate matching (§5.4.2).** Circular buffer from k0(rv) (Table 5.4.2.1-2),
skipping filler bits, repeating when E exceeds the buffer, then the row-column bit interleaver that
puts systematic bits on the stronger QAM label bits. Rate recovery adds LLRs back where they came
from, so repetitions and HARQ retransmissions combine automatically. The buffer can be limited to
N_cb = min(N, N_ref) (LBRM, always on for the DL-SCH, §7.2.5); TBS_LBRM is an input until the
transport block size of 38.214 is implemented, and the results below use the full buffer.

**Decoding.** Layered (one base row = Z_c checks in parallel), with sum-product (exact), normalised,
offset or plain min-sum check nodes, and per-code-word early termination on the syndrome.

**The reference.** No code of k information bits in n binary uses can beat the normal approximation
of Polyanskiy, Poor and Verdú (2010) by more than its small approximation error. Gray QPSK is two
independent BI-AWGN uses per symbol, so it applies exactly with n = E coded bits.

![LDPC BLER vs. the finite-blocklength limit](docs/figures/bler_ldpc_awgn.png)
![LDPC decoders compared](docs/figures/bler_ldpc_decoders.png)

- **BP is 0.57–0.62 dB from the best possible code** of the same length and rate at BLER 10⁻², for
  R = 1/3, 1/2 and 2/3 (K' = 1024, Z_c = 104, 20 layered iterations). The NR code does not get closer
  at low rate: the gap is flat across rates.
- **Plain min-sum loses 1.0 dB**: its messages are over-confident. Normalising (α = 0.75) or
  offsetting (β = 0.5) recovers most of it. Offset min-sum is the better hardware choice here:
  0.25 / 0.14 / 0.07 dB from BP at R = 1/3 / 1/2 / 2/3.
- **One normalisation factor does not fit all rates**: α = 0.75 costs 0.10 dB at R = 2/3 but 0.48 dB
  at R = 1/3. A likely reason: low rates transmit far more of BG2's extension columns, so many more
  degree-3 to -6 checks take part, and one factor cannot suit those and the degree-8 and -10 core
  checks alike. A per-row α would test this; the offset form already avoids it.
- **Min-sum also needs more iterations** (right panel): at 1.25 dB, BP averages 9.1 iterations,
  offset min-sum 11.4, normalised 12.7, plain min-sum 19.7 of 20. With early termination,
  high-SNR words take 4–5.
- **20 iterations are a compromise**, see the convergence study below.
- **Undetected errors exist**: a handful of words (14 in 8.6 × 10⁵ decodings, all in or near the waterfall)
  converged to a *different valid code word*, so the syndrome check passed. A CRC16 at the end of
  the information bits would have caught all 14; see the next section.

**Choosing α and the number of iterations** (`configs/nms_study.yaml`; every decoder on the same code words):

![Loss of normalised min-sum against alpha](docs/figures/nms_alpha.png)
![Convergence with iterations](docs/figures/nms_convergence.png)

- **The best α depends on the rate**: 0.70 at R = 1/3 and 1/2, 0.75 at R = 2/3 (steps of 0.05), at both
  error rates. The factor matters most at R = 1/3, where it runs from 0.38 dB of loss (α = 0.70) to 1.10 dB
  (α = 0.90) at BLER 10⁻². α = 0.75 is a good single choice: within about 0.08 dB of the best at every rate.
- **Every error rate falls steadily with the iteration limit and flattens out**, but not at 20. Going from 50 to 100
  iterations is worth less than 0.1 dB for min-sum and 0.03 dB for BP; stopping at 20 costs min-sum
  0.13–0.30 dB and BP 0.11–0.13 dB. At R = 1/3 min-sum is the slowest: its error rate still drops by 1.4 times
  from 50 to 100.
- **Min-sum converges more slowly than BP**, which is part of its loss at a fixed 20 iterations.

**The C++ core.** The min-sum decoder exists three times: in plain Python (one check at a time, easy to read), in
NumPy (one array operation per layer for a batch of code words) and in C++ behind pybind11. `decode()` uses C++
whenever it has been built and falls back to NumPy; BP is NumPy only, because the last bit of tanh and atanh
differs between maths libraries.

![Speed of the three min-sum decoders](docs/figures/ldpc_speed.png)

- **The outputs are bit-identical**: every a-posteriori LLR, compared as raw bytes, for all 51 lifting sizes of both
  base graphs. The C++ performs the same IEEE operations in the same order; it is compiled with
  `-ffp-contract=off`, because a fused multiply-add rounds once where NumPy rounds twice, and without `-ffast-math`.
- **C++ is 5.6–8.5 times as fast as NumPy at its best batch size and 220–350 times as fast as plain Python** (the
  figure: g++ 13, `-march=native`, one 2.3 GHz Xeon core). The machine was a shared cloud one: three runs of the
  benchmark gave 5 to 9 times and 220 to 450 times. On an Intel Mac (i7-1068NG7, Apple clang 16, Low Power Mode on) two
  runs gave 4.6 to 11 times and 250 to 520 times. Rerun `configs/ldpc_benchmark.yaml` for the numbers of yours.
- **Where the gain comes from.** The arithmetic is the same. C++ finishes one code word before the next, so its data
  stays in cache; a cyclic shift is two contiguous runs instead of an index array, so the Z_c checks of a layer
  become SIMD lanes; and there are no temporary arrays.
- **NumPy needs its batch.** With one code word per call most of its time is call overhead: C++ is then
  103 times as fast at K' = 120, and 9 times at K' = 8448.
- **One line of C++ can decide the speed.** On that Mac the first version reached only 2.9 times NumPy at K' = 1024.
  `cond ? s2[k] : s1[k]` had been compiled into AVX-512 gather instructions, which load each SIMD lane from its own
  address. Loading both values first and then selecting gives the same bits and about 8 times NumPy.
- **A whole study gains less than its decoder.** The α scan and convergence study above, repeated with the C++ core, gave
  exactly the same error counts in 8 minutes instead of 24 (4 cores). What remains is mostly BP, still in NumPy.

**Fixed point.** A chip stores an LLR in a few bits, not in 64. `decode(..., fixed=FixedPoint(bits, step))` runs the same
layered min-sum on integers: channel LLRs and messages of 4, 5, 6 or 8 bits, posteriors 2 bits wider. The step, the
LLR one integer stands for, is chosen in a separate scan, one per width for all rates (`configs/fixed_point.yaml`).

![BLER of the fixed-point decoders](docs/figures/fixed_point_bler.png)
![Loss against bits and iterations](docs/figures/fixed_point_loss.png)

- **6 bits are enough**: within 0.04 dB of floating point with the same number of iterations, for both algorithms, all three
  rates, 5, 10 and 20 iterations, at BLER 0.1 and 0.01. 8 bits gain nothing measurable on top.
- **Iterations cost more than bits.** Stopping at 10 instead of 20 loses 0.26–0.41 dB in floating point already, stopping
  at 5 about 1.0–1.5 dB. With 6 bits and 10 iterations the total is 0.27–0.43 dB, nearly all of it from the iterations.
- **5 bits** cost up to 0.08 dB with the offset rule and up to 0.18 dB with the normalised one. The offset is one whole step
  here (β = step = 0.5), so it needs no rounding.
- **4 bits** cost 0.25–0.83 dB, and the curves flatten between BLER 10⁻² and 10⁻³: more SNR hardly helps.

![Choosing the step](docs/figures/fixed_point_step.png)

- **A width means nothing without its step.** Too small a step saturates the LLRs, too large a one erases the small
  ones: at 5 bits a factor of two either way multiplies the block errors by 3 to 115. The bump of the offset rule at
  0.35 is the rounding of β: one step is 0.35 there, not 0.5.
- **Posteriors need the 2 extra bits.** A third changes nothing. With one, offset min-sum makes up to 6 times as many
  block errors; with none, nearly every block fails at 4 and 5 bits: a clipped posterior minus an old message can change sign.
- **Channel LLRs must stay below the largest message.** With 4 bits and α = 0.75 no message exceeds 5 steps, so a parity
  bit received as −7 with a single check can never be corrected, and the syndrome never clears: decoding ran 9.1 to 10.0
  of 10 iterations (offset rule, at the points of the step scan) instead of 8.0 to 8.4. The decoder therefore clips
  channel LLRs one step below the largest message. This has a price at 4 bits, up to 2.6 times the block errors at
  those points, and is almost free from 5 bits on (offset) or 6 bits on (normalised). `llr_max` overrides it.
- These are QPSK over AWGN results for K' = 1024 with 10⁴ code words per point: they say nothing about error floors
  below 10⁻³.

**Against Sionna.** NVIDIA Sionna is an independent implementation of 38.212. Same configuration in both:
1000 payload bits + CRC24A (K' = 1024), BG2, RV0, QPSK over AWGN, 20 layered iterations; each simulator
runs its own complete chain on the same payloads and noise samples.

![BLER of nrsim and Sionna](docs/figures/bler_vs_sionna.png)

- **The coded bits are identical** in 15 configurations (K' = 40 to 8448, both base graphs, QPSK to 256QAM).
  `tests/data/` keeps Sionna's output as golden vectors, so CI checks this without Sionna.
- **The Eb/N0 at BLER 0.1 agrees within 0.004 dB** for all nine rate and decoder pairs (limit: 0.2 dB).
  The two decoders disagree on at most 20 of 1000 code words at any point; Sionna uses float32 and clips
  its messages at ±20, nrsim uses float64. Each curve on its own is accurate to about ±0.03 dB (1000 code
  words per point); the shared noise is what makes the difference this precise.
- Sionna has no normalised min-sum; its plain min-sum is scaled by 0.75 through its decoder hook.

## 6. Transport blocks: CRC, segmentation, base graph selection

**Chain (38.212 §7.2).** The payload of A bits gets a CRC24A (A > 3824) or CRC16. BG2 is used if
A ≤ 292, or A ≤ 3824 and R ≤ 0.67, or R ≤ 0.25; otherwise BG1. If the result exceeds K_cb (8448 or
3840) it is cut into C = ⌈B / (K_cb − 24)⌉ equal blocks, each with its own CRC24B. Every block is
encoded and rate matched on its own; the G coded bits are shared in whole modulation symbols, so E_r
differs by at most N_L·Q_m between blocks.

**The CRC is linear** (zero initial state, no inversion): whether an error is caught depends on the
error pattern alone, not on the data. All CRCs can therefore be judged on the same decoding errors.

![Transport block BLER and error detection](docs/figures/bler_transport_block.png)

- **A transport block fails if any code block does**: BLER_TB = 1 − (1 − BLER_CB)^C holds at every
  point. The price of 5 blocks instead of 1 at nearly the same K' is only 0.07 dB at BLER 0.1, because
  the waterfall is steep.
- **Gap to the limit at BLER 0.1**: 0.47 dB for BG1 at R = 1/2, 0.60 dB for BG2 at R = 1/4, CRC overhead
  included. Not one wrong payload was acknowledged in these runs.
- **Why two CRCs.** The code block CRC says *which* block failed (early stopping, code-block-group
  retransmission); the transport block CRC covers the reassembled whole.
- **The LDPC syndrome is not enough** (right panel). With a deliberately short code (K' = 40), 4,888 of
  174,495 wrong words satisfied every parity check. CRC6 missed 46 of those and CRC11 missed 1; the
  16- and 24-bit CRCs missed none. For patterns unrelated to the generator 2^−L predicts 76 and 2.4:
  decoder errors are structured, so 2^−L is an order of magnitude here, not a law.

**BG1 or BG2?** Both can carry K' = 2048, so the selection rule can be tested on equal terms:

![BG1 vs. BG2](docs/figures/gap_bg1_bg2.png)

- **At R = 1/4 BG2 wins by 0.46 dB.** BG1 has no parity left below R = 1/3 and repeats bits, which adds
  energy but no coding gain. This is the R ≤ 0.25 rule.
- **From R = 1/3 to 3/4 they are equal** within 0.07 dB, so at this length the A ≤ 3824 and R ≤ 0.67
  boundaries are not a performance cliff.
- **At R = 5/6 BG1 wins by 0.13 dB**: only about 4 of BG2's 42 parity columns are sent. BG1 also allows blocks
  2.2 times as long, so a large transport block needs fewer of them.

## 7. The coded link over a fading channel

One transport block per slot through the whole chain: 11,784 payload bits (MCS 13 of 38.214 Table 5.1.3.1-1 on
51 PRB), two BG1 code blocks, scrambling, 16QAM, CP-OFDM, TDL-C at 3 km/h, channel estimation from DM-RS, one-tap
equaliser, log-MAP LLRs, 20 iterations of layered BP. All receivers decode the same slots.

![Coded BLER in TDL-C fading](docs/figures/bler_coded_fading.png)

**The reference.** The channel hardly changes within a slot, so no code can rescue a slot whose channel is too weak
for the rate: an outage. For the channel each slot drew, the normal approximation over parallel channels (one per
resource element, with the capacity and dispersion of 16QAM behind a bitwise demapper) gives the error rate of a very
good code. Averaged over the same slots as the measurement, the luck of the fades cancels in the gap.

| Delay spread | SNR at BLER 0.1, ideal CSI | Limit | Gap | LMMSE loss | LS loss |
|---|---|---|---|---|---|
| 10 ns | 15.0 dB | 14.5 dB | 0.51 dB | 0.02 dB | 0.77 dB |
| 100 ns | 11.5 dB | 10.9 dB | 0.60 dB | 0.10 dB | 0.75 dB |
| 300 ns | 10.8 dB | 10.2 dB | 0.63 dB | 0.23 dB | 0.81 dB |

- **Fading, not the code, sets the SNR.** Without fading the same block would need 5.2 dB at the limit. The code and
  decoder lose about as much here as over AWGN (section 6); the other 5 to 9 dB are the price of the fades.
- **Delay spread helps.** At 10 ns the 18 MHz band fades almost as one, and BLER falls by only a decade in
  about 7 dB. At 300 ns every code block spans many independent fades and needs 4.2 dB less SNR.
- **Channel estimation costs little with LMMSE**, more as the channel becomes more selective. LS costs about 0.8 dB
  everywhere: it uses no knowledge of the channel's statistics, so its loss is mostly noise.
- **Code blocks fail together.** Both blocks of a slot see the same fades, so at 100 ns and 12 dB the transport block
  BLER (0.075) is almost the code block BLER (0.071); the AWGN formula 1 − (1 − BLER_CB)² would give 0.138.
- The SNR values carry a statistical error of about ±0.4 dB at 10 ns and ±0.2 dB at 100 and 300 ns (95 %), because
  each depends on the fades drawn. The gaps and losses compare the same slots and are more precise.

## 8. Spatial multiplexing: ZF and MMSE detection

Two or four layers, one per transmit antenna (no precoding), share every resource element: y = H x / √N_t + w. The total
transmit power is fixed, so each layer gets 1/N_t of it. The receiver knows H and detects every resource element on its own.

- **ZF** inverts the channel: no interference is left, but the noise grows by [(HᴴH)⁻¹]_kk.
- **MMSE** inverts HᴴH + N0·I: it leaves a little interference and amplifies much less noise.

**Antenna correlation** follows the 3GPP test models (TS 36.101 Annex B.2.3, also used for NR): a Kronecker product of a
gNB matrix (α) and a UE matrix (β), low (0, 0), medium (0.3, 0.9) and high (0.9, 0.9), applied to every TDL tap. α and
β are the correlation of the *outermost* antennas. With four antennas the neighbours are at α^(1/9): 0.87 for α = 0.3
and 0.99 for 0.9.

![BER of ZF and MMSE with antenna correlation](docs/figures/ber_mimo.png)

SNR (dB) needed for a BER of 10⁻², uncoded QPSK, TDL-C at 100 ns:

| | 2×2 low | 2×2 medium | 2×2 high | 4×4 low | 4×4 medium, high |
|---|---|---|---|---|---|
| ZF | 19.9 | 27.4 | 34.2 | 22.8 | not reached at 40 dB |
| MMSE | 18.1 | 25.3 | 31.4 | 18.3 | not reached at 40 dB |

- **MMSE beats ZF at every point**, and the advantage does not vanish at high SNR: averages over fading are made by the
  badly conditioned channels, where the noise is never negligible.
- **Correlation costs far more than the choice of detector**: from low to high, 2×2 MMSE loses 13.3 dB.
- **Square ZF has no diversity.** Its BER falls by one decade per 10 dB for 2×2 and 4×4 alike. Without correlation,
  doubling the antennas costs ZF 3 dB (half the power per layer), while MMSE needs almost the same SNR for twice the data.
- **Four layers need four usable directions.** At medium correlation 4×4 is nearly as bad as at high: the UE antennas have the
  same β = 0.9 in both. Its BER is still 0.074 at 40 dB with MMSE. A real link would send fewer layers.
- **The 4-digit rounding of the specification matters.** Exact 4×4 matrices have eigenvalues down to 10⁻¹¹; the tabulated ones
  stop at about 10⁻⁴, and ZF lives on the weakest direction.

![Quality of the soft output](docs/figures/mimo_llr.png)

**Soft output.** Of the bits with |LLR| = L a fraction 1 / (1 + e^L) must be wrong. The right panel is the rate a bitwise
decoder can extract from the LLRs as they are (4×4, 16QAM, low correlation).

- **ZF LLRs are exact** (within 6 % in every bin): what is left after ZF is Gaussian noise. **MMSE LLRs are slightly
  too careful**, by up to 18 %: they treat the remaining interference as Gaussian, although it is a sum of a few QAM symbols.
- **The noise level must be given per stream and resource element.** One average per slot loses 0.07 of 0.48 bit at 10 dB, and
  it creates confident errors: 1.1 to 1.6 % of the bits with |LLR| between 5 and 10 are wrong at 20 dB, where at most 0.7 % should be.
- **The MMSE bias must be removed** before demapping. Forgetting it costs 0.03 bit at 10 dB and next to nothing at 30 dB.
- The same approximation makes the predicted uncoded BER of MMSE up to 16 % too low, mostly at 2×2 with high correlation, where
  the interference is a single QPSK symbol. ZF agrees with its prediction.
- Delay spread is 100 ns here because the cyclic prefix holds that channel. At 300 ns the last taps exceed it and
  leave intersymbol interference at −46 dB, which ZF amplifies like noise: its BER at 40 dB was visibly too high.
- **Not included**: channel estimation for several layers and precoding. The LDPC code follows in section 9.

## 9. Beyond linear detection: soft-output K-best

ZF and MMSE treat the other layers as noise. The maximum-likelihood detector uses what they are, QAM symbols, but would have
to compare 16⁴ = 65,536 candidates per resource element for 4×4 16QAM. K-best searches the same metric in a tree: after a QR
decomposition the metric builds up one real dimension at a time (8 levels with 4 branches each), and only the K best partial
vectors survive a level. The survivors are the list from which max-log LLRs are computed. K = 1 is successive interference
cancellation with hard decisions; K = 64 is the full search for 2×2.

![BLER of K-best and MMSE](docs/figures/bler_kbest.png)

One transport block over all layers, 16QAM, MCS 13 (R = 0.48) or 16 (R = 0.64), TDL-C at 100 ns and 3 km/h, ideal CSI, 20
iterations of normalised min-sum. All detectors decode the same slots. SNR gain over MMSE at a BLER of 0.1:

| | MMSE needs | K = 1 | K = 2 | K = 4 | K = 8 | K = 16 | K = 64 |
|---|---|---|---|---|---|---|---|
| 4×4 low, R = 0.48 | 12.9 dB | −3.0 | −1.3 | −0.3 | 0.4 | 0.7 | 0.8 |
| 4×4 low, R = 0.64 | 17.3 dB | −1.5 | 0.7 | 1.9 | 2.5 | 2.6 | 2.6 |
| 2×2 low, R = 0.64 | 16.0 dB | −2.8 | −0.7 | 0.7 | 0.9 | 0.9 | 0.9 |
| 2×2 medium, R = 0.64 | 23.6 dB | −2.7 | 1.0 | 3.5 | 4.8 | 4.8 | 4.8 |

- **The gain grows with the code rate and with the antenna correlation.** At a low rate the link works at a low SNR, where noise
  outweighs interference and MMSE is close to optimal. A higher rate or correlated antennas leave more interference.
- **K = 8 is enough at R = 0.64**, within 0.1 dB of K = 64. At R = 0.48 it still loses 0.4 dB, and K = 16 loses 0.1 dB.
- **A short list is worse than MMSE.** With K = 1 most bits have no counter-hypothesis, and the decoder is told only that they
  are reliable, not how reliable.
- **Accuracy.** Each point has at most 500 slots. Repeating the sweep with other random numbers moved the gains by up to 0.3 dB at
  4×4 and 0.5 dB at 2×2. The order of the detectors is much more certain, since they share the slots.
- MMSE is not held back by its max-log LLRs: log-MAP LLRs gave the same 25 block errors in 200 slots (4×4, R = 0.64, 17 dB).

![Gain against complexity](docs/figures/kbest_tradeoff.png)

**Complexity**, counted per received vector for 4×4 (the matrix decomposition, once per channel estimate, is not included in
either detector):

| | MMSE | K = 1 | K = 2 | K = 4 | K = 8 | K = 16 | K = 64 |
|---|---|---|---|---|---|---|---|
| Tree nodes evaluated | – | 32 | 60 | 116 | 212 | 404 | 1364 |
| Real multiplications | 128 | 156 | 212 | 324 | 528 | 936 | 3096 |

K = 8 costs 4 times the multiplications of MMSE and K = 16 costs 7 times. Sorting is not counted, and it is a large part of
K-best hardware.

![Design of the detector](docs/figures/kbest_design.png)

- **Preprocessing replaces survivors** (left; 4×4, R = 0.64, 15 dB, 400 slots). Sorted QR of the MMSE-extended channel [H; √N0·I]
  reaches with K = 8 the BLER that plain QR needs K = 16 for. It finds the maximum-likelihood vector in 99.5 % of the resource
  elements with K = 8, plain QR in 94.9 %.
- **The clipping level matters as much as K** (right). It is the LLR given to every bit on which all candidates agree. With K = 4
  a level of 40 instead of 5 raises BLER from 0.19 to 0.66, no better than MMSE: rare wrong bits become confident ones.
  With K = 64 the level does not matter from 5 upwards. All results above use 5.
- **Sionna 2.2.1** has a scaling error in the real-valued mode of its K-best detector: 16QAM amplitudes are too small by √(3/4).
  `validation/sionna_kbest.py` corrects it before comparing; Sionna's complex mode is not affected and confirms the correction.
- **Not included**: MMSE-SIC with decoder feedback, channel estimation for several layers, a C++ version of the search.

## 10. Synchronisation: PSS timing and carrier frequency offset

So far every receiver knew where the symbols start and had the transmitter's carrier frequency. A phone that has just been
switched on knows neither. It finds both from the SS/PBCH block (38.211 §7.4.2, §7.4.3), of which it knows only the subcarrier
spacing and the place in the band. With the carrier frequency offset (CFO) in subcarrier spacings:

1. **Search**: correlate with the three PSS, each at offsets half a subcarrier apart. The peak gives time, PSS and a coarse CFO.
2. **Fractional CFO**: a cyclic prefix and its original, one symbol length later, differ by the phase 2πε. This gives ε modulo 1.
3. **Integer CFO**: of the candidates ε + g only the right one leaves a PSS peak.
4. **Fine timing**: a parabola through the peak, with the CFO removed.
5. **Cell identity**: the SSS, 336 sequences.

![Timing and CFO errors](docs/figures/sync_rmse.png)

One block per attempt, 1000 attempts per point, cell, CFO (within ±75 kHz, 21 ppm at 3.5 GHz) and time all random, the rest of the
51 RB full of data. The errors are those of the detected blocks; the detection rate is in the second figure.

| | AWGN | TDL-C, 100 ns | TDL-C, 300 ns |
|---|---|---|---|
| SNR for 90 % detection | −6.7 dB | −0.5 dB | −1.4 dB |
| RMS timing error at 0 / 10 / 30 dB (samples of 32.6 ns) | 0.27 / 0.08 / 0.01 | 2.4 / 3.2 / 2.9 | 5.8 / 5.9 / 6.1 |
| RMS CFO error at 0 / 10 / 30 dB (Hz) | 853 / 225 / 48 | 1350 / 325 / 82 | 1135 / 321 / 142 |

- **In AWGN both estimators do what theory allows.** Timing sits on the Cramér-Rao bound. Without interpolation it would stop at
  0.29 samples, the rounding error 1/√12.
- **In fading the timing error does not depend on the SNR.** The peak marks the strongest path, the error is measured from the first
  one; the peak is late by 2.0 samples on average at 100 ns and by 5.0 at 300 ns. In 1 of 1000 blocks at 300 ns and 30 dB the strongest
  path came 40 samples late, which counts as a miss here.
- **The FFT window must therefore start early.** A late window contains the next symbol, an early one only costs cyclic prefix. At
  300 ns and 30 dB, 94 % of the estimates are more than half a sample late, 15 % after moving the window by 8 samples and 1 % after 16
  (of 72 samples of prefix). At 100 ns 8 samples leave 2 %.
- **The CFO error has a floor**: 48 Hz in AWGN, because the filter that isolates the block lets neighbouring symbols ring into the
  prefix, and more in fading, where the previous symbol reaches into it. That is why only the last three quarters of each prefix are used. At
  142 Hz, 0.5 % of a subcarrier, the interference between subcarriers it causes is about π²ε²/3 = −41 dB.

![Detection rate](docs/figures/sync_detection.png)

- **The search needs a frequency grid.** An offset of ε scales the peak by sinc²(ε): 3.9 dB are lost at half a subcarrier, everything at a
  whole one. Searching at zero offset only finds 84 % of the blocks at ε = 0.5 and at most 2 % from 0.75 on, at −4 dB in AWGN.
  Half a subcarrier per step keeps the loss below 0.9 dB.
- **Fading costs 5 to 6 dB of sensitivity** with a single block: 3.8 MHz fade almost together, so some blocks are simply weak. More delay
  spread helps a little. A real phone can add up several blocks; at first it may assume one every 20 ms.
- **The cell identity needs more SNR than the PSS** (dotted): 90 % right at about −4 dB in AWGN.
- **Not included**: combining several blocks, a detection threshold with its false alarm rate (the strongest peak is always taken), and PBCH
  decoding (its symbols are random QPSK here). The next section uses the estimates in the PDSCH link.

## 11. Residual CFO: inter-carrier interference and BLER

After synchronisation a little CFO is left: the estimate is noisy, and the oscillator drifts until the next block. 38.101-1 §6.4.1
asks a phone for 0.1 ppm, which is 350 Hz at 3.5 GHz or ε = 0.0117 subcarrier spacings at 30 kHz. A CFO of ε does two things to an OFDM
receiver:

- **Phase**: symbol l is turned by 2πε·l·(N + N_CP)/N. Between the two DM-RS symbols (2 and 11) that is 35° for ε = 0.01.
- **Inter-carrier interference (ICI)**: the subcarriers are no longer orthogonal, and 1 − sinc²(ε) ≈ π²ε²/3 of the power leaks into the
  others. That is −35 dB for ε = 0.01 and −15 dB for ε = 0.1.

![ICI power against theory](docs/figures/ici_power.png)

Measured in noiseless slots, the ICI is within 0.05 dB of theory for ε from 0.005 to 0.5, on a flat channel and on TDL-C. The first and last
subcarriers have neighbours on one side only and see about 3 dB less.

![SNR loss against residual CFO](docs/figures/bler_residual_cfo.png)

One transport block per slot over 51 RB, TDL-C at 100 ns and 3 km/h, LMMSE channel estimation, perfect timing. All receivers decode the
same slots:

- **no correction**: the estimator takes the channel as nearly constant over the slot, which is right for 3 km/h without CFO;
- **interpolated in time**: the same estimator, told to expect 300 Hz of Doppler, so that it follows the phase from one DM-RS symbol to the other;
- **DM-RS tracking**: the phase between the two DM-RS symbols gives the CFO (up to ±1.56 kHz), which is removed from the samples before
  a second FFT;
- **phase turned back, ICI left**: what the ICI alone costs, for a receiver that knows its power.

SNR loss at a BLER of 0.1:

| ε (CFO at 30 kHz) | 0.0025 (75 Hz) | 0.005 (150) | 0.0075 (225) | 0.01 (300) | 0.0117 (350) | 0.015 (450) | 0.02 (600) | 0.03 (900) |
|---|---|---|---|---|---|---|---|---|
| 16QAM R = 0.48 (11.7 dB without CFO), no correction | 0.1 | 0.5 | 1.7 | 3.0 | 5.0 | 8.9 | 12.2 | > 13 |
| 16QAM, interpolated in time | 0.0 | 0.0 | 0.0 | 0.1 | 0.1 | 0.1 | 0.3 | 2.3 |
| 64QAM R = 0.65 (20.4 dB without CFO), no correction | 0.3 | 2.5 | 4.9 | 6.9 | 7.9 | 9.8 | > 10 | – |
| 64QAM, interpolated in time | 0.1 | 0.0 | 0.0 | 0.1 | 0.2 | 0.6 | 3.2 | – |

DM-RS tracking: 0.0 dB for both at every CFO tried (0.0117 and 0.05).

- **A small CFO hurts through the phase, not through the ICI.** At 350 Hz the ICI is 33 dB below the signal and would cost next to nothing, yet
  16QAM loses 4.7 dB and 64QAM 7.9 dB (both ±0.1 dB, 8000 slots per point with `validation/residual_cfo_headline.py`). The estimator
  averages two DM-RS symbols that are turned by 40° against each other, and the estimate is wrong in phase for most of the slot.
- **Compensation recovers all of it.** The tracker measures the CFO with an RMS error of 7 Hz at 12 dB and 4 Hz at 20 dB (theory for AWGN: 5 and
  2 Hz; fading and its 10 Hz of Doppler add to it). The loss that remains is below 0.02 dB.
- **The estimator matters as much as the CFO.** One that expects the phase to move follows small offsets without knowing the CFO, and costs up
  to 0.1 dB when there is none. From about 600 Hz on it no longer keeps up, and it never removes the ICI.
- **The ICI alone** costs 16QAM 0.3 / 1.3 / 2.8 dB at ε = 0.05 / 0.1 / 0.15 and 64QAM 0.2 / 0.5 / 1.4 / 3.0 dB at 0.02 / 0.03 / 0.05 / 0.07. Theory,
  the finite-blocklength limit with the ICI added to the noise and 0.9 dB for the losses of this receiver, is within 0.2 dB of every value.
- **The demapper should know the ICI power.** Without it the LLRs are too confident, and the loss at the largest CFO of each row grows by 0.4 to
  0.9 dB.
- **Accuracy.** The curves have at most 800 slots per point, which leaves about 0.3 dB of uncertainty in a loss of several dB; hence 5.0 in the
  table and 4.7 above. Differences between receivers at the same CFO are much more certain, since they share the slots.

![The whole link](docs/figures/bler_sync_link.png)

Here nothing is known in advance: time, cell identity and a CFO within ±75 kHz are drawn at random. The receiver finds one SS/PBCH block
(section 10), removes the CFO, starts its FFT windows 16 samples early and decodes the 16QAM transport block of the next slot. SNR for a BLER of 0.1:

| | TDL-C, 100 ns | TDL-C, 300 ns |
|---|---|---|
| time and CFO known | 11.9 dB | 11.5 dB |
| CFO left in | BLER ≥ 0.99 at every SNR | BLER ≥ 0.99 at every SNR |
| CFO from the SS/PBCH block | 13.9 dB (+2.1) | 15.1 dB (+3.7) |
| the same, channel interpolated in time | 11.9 dB (+0.1) | 11.6 dB (+0.2) |
| CFO from the SS/PBCH block, then DM-RS tracking | 11.9 dB (+0.0) | 11.5 dB (+0.0) |

- **One block is not accurate enough.** It leaves an RMS error of 230 to 290 Hz at 11 to 12 dB, which costs 2 dB at 100 ns and 3 to 4 dB at
  300 ns (an earlier run with other random numbers gave 3.0 dB). DM-RS tracking brings the error down to 7 Hz.
- **The two estimators complement each other.** The block covers a wide range coarsely, the DM-RS a narrow one (±1.56 kHz) finely. Below 12 dB up to
  1.2 % of the block estimates are too far off for the DM-RS.
- **Not included**: averaging over several blocks, a tracking loop over many slots, TRS and PT-RS, phase noise, a sampling clock that is off by
  the same ppm as the carrier.

## 12. Link adaptation: MCS, transport block size and throughput

A good channel can carry more bits than a bad one. In NR a 5-bit index, the MCS, sets modulation and code rate (38.214 Table 5.1.3.1-1), and
with the allocation it gives the transport block size (§5.1.3.2). `nr/tbs.py` implements Tables 1 to 3 and the size calculation; 10,431 sizes
equal those of py3gpp. Here the allocation is the one of the sections before: 51 RB, 6120 data resource elements (REs) per slot.

![BLER of the MCS](docs/figures/bler_mcs.png)

**Left: the lookup table.** All 29 MCS in AWGN, offset min-sum (β = 0.5), 20 iterations. Each curve is a waterfall 0.1 to 0.2 dB wide, kept as two
numbers: the SNR where half the blocks fail, and the width. At a BLER of 0.1 they are 0.58 to 1.30 dB from the finite-blocklength limit.

**Right: six of them over TDL-C** at 100 ns and 3 km/h, 600 slots per SNR, every MCS on the same slots. SNR for a BLER of 0.1:

| MCS | Modulation, code rate | Transport block | Bits per RE | AWGN | TDL-C, channel known | TDL-C, LMMSE | Predicted from the table |
|---|---|---|---|---|---|---|---|
| 4 | QPSK, 0.30 | 3752 | 0.61 | −1.7 dB | 3.1 dB | 3.2 dB | 3.0 dB |
| 8 | QPSK, 0.59 | 7168 | 1.17 | 2.1 dB | 8.0 dB | 8.3 dB | 8.0 dB |
| 13 | 16QAM, 0.48 | 11784 | 1.93 | 6.1 dB | 11.7 dB | 11.7 dB | 11.7 dB |
| 18 | 64QAM, 0.46 | 16896 | 2.76 | 9.9 dB | 15.6 dB | 15.7 dB | 15.4 dB |
| 22 | 64QAM, 0.65 | 24072 | 3.93 | 13.5 dB | 20.0 dB | 20.0 dB | 19.7 dB |
| 26 | 64QAM, 0.85 | 31240 | 5.10 | 17.4 dB | 26.7 dB | 26.8 dB | 25.9 dB |

The prediction (dashed) turns the SNRs of all REs of a slot into one effective SNR, the one with the same mean mutual information, and looks it
up in the AWGN table. Two runs with different fades differ by up to 0.4 dB in the TDL-C columns; the columns of one row share their slots and
compare more precisely.

![Throughput against the Shannon limit](docs/figures/throughput_envelope.png)

**Throughput** is (1 − BLER) × bits per RE. How close it is to "the Shannon limit" depends on which limit and on how the MCS is chosen. Gaps in SNR at
equal throughput, average and range over 0.6 to 4.5 bits per RE:

| How the MCS is chosen | Shannon limit for it | Gap |
|---|---|---|
| AWGN, best of 29 MCS | log2(1 + SNR) | **2.2 dB** (1.3–3.1) |
| AWGN, best of the six | log2(1 + SNR) | 3.7 dB (1.3–5.7) |
| TDL-C, one MCS per average SNR, best of the six (the envelope) | best fixed rate, max R · P(capacity of the slot ≥ R) | **3.2 dB**; 7.9 dB (6.1–10.8) to the ergodic capacity |
| TDL-C, MCS chosen for every slot, the six | ergodic capacity E[log2(1 + \|h\|²·SNR)] | 5.0 dB (4.4–6.9) |
| TDL-C, MCS chosen for every slot, all 29 | ergodic capacity | **3.4 dB** (2.8–4.5) |

- **Following the channel is worth about 3 dB** with the same six MCS: 7.9 dB from the ergodic capacity with one MCS per average SNR, 5.0 dB when
  it is chosen for every slot. The finer steps of all 29 bring another 1.6 dB. Most of the 7.9 dB is not the code's fault: even an ideal code at a
  fixed rate stays 4.8 dB away, because a slot too weak for the rate is lost.
- **The envelope does not want a BLER of 0.1.** Its best MCS loses between 1 % and 37 % of the blocks, 11 % in the median. Going up one step pays as soon
  as the BLER is below 1 − (ratio of the bits per RE), and the steps between six MCS are large. Insisting on a BLER of at most 0.1 costs
  another 1.1 dB.
- **The table is slightly optimistic over fading.** For the 64QAM MCS it must be moved by 0.3 dB of effective SNR to explain the losses, for the
  others by about 0.1 dB or less. In average SNR that is up to 0.8 dB for MCS 26. One reason is that neighbouring subcarriers fade
  together: in a side check with 300 slots, spreading the REs at random over the band removed all of the extra errors of MCS 22 and half of those
  of MCS 26.
- **Hence the margin.** The choice per slot reads the table 0.5 dB below the effective SNR, the best value in a separate pilot run. Without it, with 29
  closely spaced MCS, 13 % of the blocks are lost instead of 0.4 %, and the average gap grows from 3.4 to 4.9 dB. A real base station finds this
  margin with an outer loop driven by ACK and NACK.
- **At the right end the table runs out**: 64QAM at rate 0.93 carries 5.5 bits per RE, whatever the SNR. Table 2 (256QAM) or more layers go further.
- **Found on the way**: at 33 dB the min-sum decoders lost 1 block in 200 of MCS 8. QPSK LLRs reach 15,000 there, beyond the decoder's internal
  limit of 10,000. Channel LLRs are now limited to 1000. Earlier results are unaffected: 4900 decodings at the highest SNRs of section 11 fail for
  exactly the same blocks with and without this limit.
- **Not included**: retransmissions (HARQ), so a lost block counts as nothing; CQI feedback and its delay, which matter at higher speed; the outer
  loop. REs for DM-RS and control are left out on both sides; over all 168 REs of an RB and slot every throughput is 0.71 times as large.

## Reproducing everything

```bash
nrsim reproduce            # every experiment above with its acceptance check; refreshes docs/figures (~240 min on 4 cores)
nrsim reproduce --quick    # smoke run of the same, into results/reproduce_quick/ (~24 min)
```

`docs/figures.yaml` maps each figure to the experiment that makes it; `docs/summaries.json` holds the
acceptance summary of the last full run. Single experiments:

```bash
nrsim list                                          # available experiments
nrsim run configs/ce_compare.yaml -j 0 --check      # all cores; exit 1 if the acceptance check fails
nrsim run configs/ce_compare.yaml --quick           # ~10x fewer trials, for debugging
nrsim run configs/ofdm_fading.yaml --set params.channel.max_doppler_hz=1000
```

Each run writes `results.csv` (one row per point), `summary.json` (acceptance checks),
`config_used.yaml` (the exact config, overrides included) and its figures.

The comparison with Sionna is separate, because Sionna needs PyTorch and a newer numpy. Use another
environment, or open `notebooks/02_sionna_compare.ipynb` in Google Colab:

```bash
pip install -r validation/requirements-sionna.txt && pip install --no-deps -e .
python validation/sionna_compare.py -j 0            # ~30 min on 4 cores; --quick for a short run
python validation/sionna_kbest.py                   # K-best golden vectors, a few seconds
```

`validation/py3gpp_sync.py` and `validation/py3gpp_tbs.py` store the PSS and SSS and the transport block sizes of py3gpp. They
need only `pip install py3gpp==0.6.0`.

`validation/residual_cfo_headline.py -j 0` measures the loss at a CFO of 350 Hz again with ten times the slots (~13 min).

## Setup (macOS Intel or Apple silicon, Linux)

On macOS with conda installed, `bash setup_mac.sh` does all of the following and also runs the tests.

```bash
conda create -n nrsim python=3.11 -y      # or: python3.11 -m venv .venv && source .venv/bin/activate
conda activate nrsim
pip install -r requirements.txt           # pinned, same as CI
pip install -e .                          # editable install: the `nrsim` command and the C++ decoder core
pytest -m "not slow"                      # fast suite, about 1 min
```

**C++ core.** `pip install -e .` compiles it for this machine and needs a C++17 compiler (macOS:
`xcode-select --install`; Linux: g++ or clang++). Without one, `NRSIM_NO_CPP=1 pip install -e .` leaves the core
out: decoding then uses NumPy, slower but with the same results. Run `pip install -e . --no-deps` again after
editing the `.cpp` file. To check: `python -c "from nrsim.coding import cpp_available; print(cpp_available())"`.

If macOS stops with `fatal error: 'cstddef' file not found`, the C++ headers of the Command Line Tools are incomplete.
Reinstall the tools, or point the compiler to the copy in the SDK, which is needed for every rebuild:

```bash
CPLUS_INCLUDE_PATH="$(xcrun --show-sdk-path)/usr/include/c++/v1" pip install -e . --no-deps
```

**Jupyter.** `pip install -r requirements-dev.txt`, then
`python -m ipykernel install --user --name nrsim --display-name "Python (nrsim)"` and pick that kernel.
Start from `notebooks/01_quickstart.ipynb`. Notebooks call into `nrsim`; the simulator code stays in
`src/nrsim/`, where it is tested.

## Design

```
src/nrsim/
  modulation.py      38.211 §5.1 QAM mapper; max-log / log-MAP demapper (per axis, exact)
  nr/numerology.py   carrier: mu, RBs, FFT size, CP length of every symbol (38.211 §4, §5.3.1)
  nr/sequences.py    Gold sequence c(n) (38.211 §5.2.1)
  nr/dmrs.py         PDSCH DM-RS type 1, single symbol, ports 1000-1003 (38.211 §7.4.1.1)
  nr/tbs.py          MCS Tables 1-3 (38.214 §5.1.3.1), transport block size (§5.1.3.2), TBS_LBRM (38.212 §5.4.2.1)
  nr/ssb.py          PSS, SSS and the SS/PBCH block (38.211 §7.4.2, §7.4.3)
  nr/pdsch.py        scrambling (38.211 §7.3.1.1); layer mapping (§7.3.1.3); data RE mask and mapping, k first
                     then l (§7.3.1.5)
  ofdm.py            CP-OFDM modulation / demodulation with a unitary FFT
  channel/awgn.py    complex AWGN
  channel/tdl.py     TDL-A / TDL-C (38.901 §7.7.2): delay scaling, sum-of-sinusoids Jakes fading,
                     fractional-delay filters, time-varying convolution, ideal CSI
  channel/mimo.py    N_r × N_t TDL channel with 3GPP antenna correlation (Kronecker model)
  receiver/          LS (frequency / time interpolation) and LMMSE (frequency then time;
                     exponential / flat / genie priors) channel estimation; ZF and MMSE equalisers;
                     mimo.py: ZF and MMSE detection of several layers with per-stream noise levels;
                     kbest.py: soft-output K-best detection, sorted MMSE-QR, complexity counts;
                     sync.py: PSS search, CFO from the cyclic prefix and the PSS, fine timing, cell identity;
                     cfo.py: common phase of each symbol and the residual CFO from the DM-RS
  coding/            38.212 shared-channel coding. crc.py: all CRCs of §5.1; segmentation.py: base graph
                     rule, code blocks, E_r; ldpc.py: BG1 / BG2, lifting, encoder, layered decoder
                     (BP / normalised / offset / plain min-sum); _ldpc_core.cpp: its C++ min-sum core, floating
                     and fixed point; fixed_point.py: the number format; ldpc_python.py: min-sum in plain Python,
                     as reference; rate_matching.py: matching and recovery; transport.py: the whole DL-SCH chain,
                     payload to coded bits and back
  link_adaptation.py BLER of an MCS in AWGN as two numbers, effective SNR of a fading slot, choice of the MCS
  theory.py          AWGN and Rayleigh BER of Gray QAM; the "gap in dB" metric; BI-AWGN capacity,
                     dispersion and the finite-blocklength normal approximation, in AWGN and over fading channels;
                     timing bound and error of the cyclic-prefix CFO estimate; inter-carrier interference of a CFO;
                     ergodic capacity and the best fixed rate of a fading link
  metrics.py         EVM, NMSE
  sim/runner.py      Monte Carlo engine: error-count stopping, multiprocessing, seeded per point
  experiments/       one module per experiment: trial function + run() + figures + acceptance check
  reproduce.py       re-runs every README experiment from docs/figures.yaml
  config.py, cli.py  YAML configs with --set overrides; the `nrsim` command
configs/             one YAML per experiment
docs/                figures, their manifest, and the last acceptance summaries
validation/          comparisons with NVIDIA Sionna and py3gpp (own environments), source of the golden vectors in tests/data/
notebooks/           exploration; imports nrsim, no simulator logic
tests/               unit tests per block, regression tests against theory, end-to-end CLI runs
```

**Conventions**

- Symbols have unit average energy and noise is CN(0, N0), so N0 = 10^(−Es/N0[dB]/10). With the
  unitary FFT, SNR always means Es/N0 per resource element.
- Fading channels have unit average power (E|H|² = 1). Each tap's delay filter has an 8-sample bulk
  delay (inside the CP), which shows up in H as a linear phase, like an unknown propagation delay;
  LMMSE priors are given that offset, the equivalent of perfect timing.
- Ideal CSI for a time-varying channel is the tap gains averaged over each symbol's FFT window;
  Doppler-induced inter-carrier interference is not in H and acts as extra noise.
- LLR = ln P(b=0|y) / P(b=1|y); positive favours 0; hard decision is `llr < 0`.
- Each SNR point draws from its own child of `SeedSequence(seed)`: results are identical on 1 or 8
  cores and across machines.
- A point stops after `target_errors` errors or `max_trials` trials. 100 errors give about ±20 %
  relative accuracy at 95 % confidence; 1000 give about ±6 %.
- Simplifications are listed at the top of each module (e.g. the bandwidth part starts at CRB 0;
  PDSCH mapping type A to the end of the slot; the receiver knows N0).

## Testing

| Suite | What it checks |
|---|---|
| `test_modulation.py` | every label against the 38.211 formulas; Gray property; unit energy; per-axis demapper equals a brute-force 2-D demapper (max-log and log-MAP); closed-form QPSK LLR |
| `test_theory.py` | BER formula against textbook QPSK and 16QAM expressions; Rayleigh integral against the QPSK closed form; inverse and gap sign; BI-AWGN capacity at the 0.187 dB rate-1/2 limit; dispersion vs. direct integration; normal approximation monotone and approaching capacity; 16QAM and 64QAM capacity and dispersion vs. simulated LLRs; parallel channels reduce to the AWGN formula |
| `test_runner.py` | stopping rules, unbiased estimate, determinism across worker counts, config overrides |
| `test_awgn_regression.py` | simulated BER within 0.2 dB of theory for all modulations and both demappers |
| `test_numerology.py` | CP lengths per symbol and slot for mu = 0..4; 1 ms subframes; FFT sizes; DC subcarrier |
| `test_dmrs.py` | Gold sequence vs. bit-level reference; c_init; DM-RS position table; comb offsets; absolute sequence index; 3 dB boost; OCC orthogonality; data RE counts |
| `test_ofdm.py` | lossless loopback; CP is the symbol tail; energy per symbol; subcarrier frequency; noise per RE; batched grids; PDSCH-over-OFDM BER vs. theory |
| `test_tdl.py` | tables normalised; delay scaling; in-band accuracy of the delay filters; interpolated vs. exact fading; Y = H·X; tap powers; Jakes correlation; frequency correlation; Rayleigh tail; fading link vs. expected errors |
| `test_receiver.py` | interpolation weights; exactness on flat and linearly varying channels; LS pilot error = N0/\|X\|²; SISO MMSE = ZF after bias removal; biased MMSE has lower MSE; receivers share one link |
| `test_lmmse.py` | valid correlations; closed forms; measured MSE = predicted MSE when the prior is true; time-filter limits; prior construction; genie < practical < LS on the link |
| `test_ldpc.py` | lifting sets; BG1 and BG2 table structure (dual-diagonal core, identity extension, shift ranges); K_b / Z_c selection; H from the lifting definition; H·c = 0 for all 51 lifting sizes of both graphs; encoder = independent GF(2) solve; linearity; BP check node = exact parity-check APP; min-sum variants vs. their definition; decoding through puncturing and filler; per-word early stop; BP better than min-sum |
| `test_ldpc_backends.py` | plain Python, NumPy and C++ return identical bytes: every min-sum variant, all 51 lifting sizes of both graphs, ties, zeros, saturation, iteration limits; no decoder changes its input; backend choice and fallback; the C++ core refuses indices outside the code; the benchmark's acceptance logic |
| `test_fixed_point.py` | number format; integer check node = its definition in exact fractions; equals the floating-point decoder when nothing is rounded or saturated; a wrong parity bit in a single check is corrected; C++ = NumPy for seven formats, every variant and all 51 lifting sizes; formats that could overflow are refused; step choice, loss table and acceptance logic of the study |
| `test_sionna_vectors.py` | CRC24A, encoder, rate matching and interleaver equal Sionna's output bit by bit: 15 configurations, both base graphs, Q_m 2–8 |
| `test_nms_study.py` | a larger iteration limit only continues words that have not converged; the α scan and the convergence study share code words |
| `test_rate_matching.py` | k0 table for both graphs; limited buffer; bit selection and interleaving equal the spec's loops for rv 0–3, Q_m 1–8, short / full / repeated E; punctured and filler bits never sent; rate recovery is the transpose; repetition and HARQ combining add LLRs |
| `test_crc.py` | every CRC vs. bit-by-bit long division and published check values; linearity; single errors and bursts up to L always caught; exactly 2^(n−L) of all 2^n error patterns missed |
| `test_transport.py` | base graph and CRC rules at their boundaries; segmentation and E_r vs. the spec's loops; encoder equals the chain of its parts; noiseless round trips (1–3 blocks, 1–2 layers, QPSK–256QAM, LBRM); a lost block is located; a valid but wrong code word is caught; a very reliable channel with a deep fade does not upset any decoder |
| `test_coded_fading.py` | scrambling sequence; the payload survives the link only with descrambling; every receiver decodes at high SNR and fails at very low SNR, as the reference predicts; the acceptance logic rejects a link that is too good, too lossy or lets an error through |
| `test_mimo.py` | correlation matrices vs. their definition, positive semi-definite for all sizes, correction constant of the specification; MIMO TDL equals the SISO channel for one antenna pair, is linear, has the requested correlation; Y = H·X; layer mapping vs. Table 7.3.1.3-1; ZF and MMSE: exact without noise, equal to the one-tap equaliser for one antenna, MMSE equal to the textbook covariance form, reported noise = measured error, unbiased, SINR never below ZF; LLRs equal joint maximum likelihood on an orthogonal channel; square ZF vs. the Rayleigh closed form; the acceptance logic rejects wrong orderings and dishonest LLRs |
| `test_kbest.py` | QR factors of the extended channel; sorting rule; full search equals exhaustive maximum likelihood (QPSK 4×4, 16QAM and 64QAM 2×2) with every preprocessing; LLRs equal Sionna's K-best (5 cases, K = 4 to 256); one survivor = successive cancellation; one stream = the scalar demapper; clipping of missing counter-hypotheses; complexity counts by hand; the coded link; the acceptance logic rejects a K-best that loses to MMSE, a gain that falls with K or an undetected error |
| `test_sync.py` | PSS and SSS of all 1008 cells equal py3gpp's; m-sequence autocorrelation; mapping vs. Table 7.4.3.1-1; sinc² loss of the peak; the cyclic prefix sees the CFO modulo one subcarrier; exact timing, CFO and cell identity without noise for seven offsets, four numerologies, FFT sizes and block positions; fractions of a sample; timing bound = numerical Fisher information; CFO theory = the textbook form for white signals; errors follow both in AWGN; the acceptance logic rejects errors that are too large, too small or a missed block |
| `test_residual_cfo.py` | leakage between subcarriers = the DFT of the rotation; its powers add up to one; half the interference at the edges of the band; received grid = attenuation, common phase and interference written out as a sum, for three numerologies; CFO from the DM-RS over its whole range for 2, 3 and 4 DM-RS symbols, its wrap-around beyond, its error vs. theory; tracking rescues slots the plain receiver loses; the whole link from unknown time and CFO; the acceptance logic rejects interference off theory, a loss that stays after tracking, an uncorrected receiver without loss or an undetected error |
| `test_tbs.py` | MCS Table 1 and 10,431 transport block sizes equal py3gpp's (every MCS, 1 to 273 RB, 1 to 4 layers); size and highest efficiency of Tables 1–3; MCS 13 on 51 RB step by step; the boundary at N_info = 3824; sizes never fall as the allocation grows; no padding after segmentation; TBS_LBRM; refused inputs |
| `test_link_adaptation.py` | the fit recovers a known waterfall; the effective SNR of a flat channel is its SNR; the choice takes the fastest MCS that meets the BLER target, or the most robust one, and a margin moves it; the offset of the table is found again; an MCS without a chance is not decoded; ergodic capacity and best fixed rate vs. simulation; every MCS of a slot sees the same channel and noise; the trial at very high and very low SNR; the acceptance logic rejects throughput above the limit, a choice per slot that does not help, a wrong prediction or undetected errors |
| `test_reproduce.py` | every config and README figure is in the manifest; reproduce runs end to end |

`pytest -m "not slow"` runs in about a minute and is what CI runs on every push. `pytest` adds the full
sweeps with their acceptance checks (about 240 minutes on 4 cores; the nine coded sweeps dominate).

## Roadmap

- [x] QAM mapping and soft demapping, Monte Carlo engine, AWGN validation
- [x] OFDM numerology, resource grid, PDSCH DM-RS (38.211)
- [x] TDL-A / TDL-C fading with Jakes Doppler (38.901)
- [x] LS and LMMSE channel estimation from DM-RS, ZF / MMSE equalisation, model-mismatch study
- [x] LDPC BG2 encoder, layered BP / min-sum decoders, rate matching (38.212), finite-blocklength validation
- [x] CRC, code block segmentation, LDPC BG1 and base graph selection: the DL-SCH coding chain (38.212 §7.2)
- [x] LDPC chain against NVIDIA Sionna; min-sum factor scan and iteration convergence
- [x] Coded PDSCH through OFDM and TDL-C fading, against the limit for the channels drawn
- [x] MCS tables and transport block size (38.214) with TBS_LBRM
- [ ] HARQ with incremental redundancy
- [x] LDPC min-sum core in C++ (pybind11), bit-identical to NumPy
- [x] Fixed-point LDPC decoder study
- [x] 2×2 / 4×4 spatial multiplexing with antenna correlation: ZF and MMSE with soft output
- [x] Soft-output K-best detection, coded BLER against MMSE, complexity against K
- [x] Synchronisation: PSS timing, fractional and integer CFO, cell identity
- [x] Residual CFO: inter-carrier interference, its effect on BLER, compensation in the link
- [ ] Memory-polynomial DPD (EVM / ACLR)
- [x] Link adaptation: BLER table of every MCS, choice per slot, throughput against the Shannon limit
- [ ] Outer loop (OLLA), CQI feedback and its delay

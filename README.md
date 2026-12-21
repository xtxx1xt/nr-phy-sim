# nr-phy-sim

A 5G NR physical-layer link-level simulator written to 3GPP TS 38.211 / 38.214 / TR 38.901, with
channel coding, MIMO and digital mitigation of RF impairments on the roadmap. Every block is validated
against closed-form theory, an independent reference implementation, or its own statistical definition,
and all of it is reproducible with one command.

```
TX:  bits → [LDPC]* → QAM (38.211 §5.1) → resource grid + DM-RS (§7.4.1.1) → CP-OFDM (§5.3.1)
                                                                                   ↓
                                                         TDL-A / TDL-C fading, Jakes Doppler (38.901 §7.7.2)
                                                                                   ↓  + AWGN
RX:  bits ← [LDPC]* ← soft LLR demapper ← ZF / MMSE ← LS / LMMSE channel estimation ← OFDM demodulation

* not yet implemented; see the roadmap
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

## Reproducing everything

```bash
nrsim reproduce            # every experiment above with its acceptance check; refreshes docs/figures (~10 min)
nrsim reproduce --quick    # smoke run of the same, into results/reproduce_quick/ (~1 min)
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

## Setup (macOS Intel or Apple silicon, Linux)

On macOS with conda installed, `bash setup_mac.sh` does all of the following and also runs the tests.

```bash
conda create -n nrsim python=3.11 -y      # or: python3.11 -m venv .venv && source .venv/bin/activate
conda activate nrsim
pip install -r requirements.txt           # pinned, same as CI
pip install -e .                          # editable install, provides the `nrsim` command
pytest -m "not slow"                      # fast suite, about 20 s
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
  nr/pdsch.py        data RE mask and mapping, k first then l (38.211 §7.3.1.5)
  ofdm.py            CP-OFDM modulation / demodulation with a unitary FFT
  channel/awgn.py    complex AWGN
  channel/tdl.py     TDL-A / TDL-C (38.901 §7.7.2): delay scaling, sum-of-sinusoids Jakes fading,
                     fractional-delay filters, time-varying convolution, ideal CSI
  receiver/          LS (frequency / time interpolation) and LMMSE (frequency then time;
                     exponential / flat / genie priors) channel estimation; ZF and MMSE equalisers
  theory.py          AWGN and Rayleigh BER of Gray QAM; the "gap in dB" metric
  metrics.py         EVM, NMSE
  sim/runner.py      Monte Carlo engine: error-count stopping, multiprocessing, seeded per point
  experiments/       one module per experiment: trial function + run() + figures + acceptance check
  reproduce.py       re-runs every README experiment from docs/figures.yaml
  config.py, cli.py  YAML configs with --set overrides; the `nrsim` command
configs/             one YAML per experiment
docs/                figures, their manifest, and the last acceptance summaries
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
| `test_theory.py` | BER formula against textbook QPSK and 16QAM expressions; Rayleigh integral against the QPSK closed form; inverse and gap sign |
| `test_runner.py` | stopping rules, unbiased estimate, determinism across worker counts, config overrides |
| `test_awgn_regression.py` | simulated BER within 0.2 dB of theory for all modulations and both demappers |
| `test_numerology.py` | CP lengths per symbol and slot for mu = 0..4; 1 ms subframes; FFT sizes; DC subcarrier |
| `test_dmrs.py` | Gold sequence vs. bit-level reference; c_init; DM-RS position table; comb offsets; absolute sequence index; 3 dB boost; OCC orthogonality; data RE counts |
| `test_ofdm.py` | lossless loopback; CP is the symbol tail; energy per symbol; subcarrier frequency; noise per RE; batched grids; PDSCH-over-OFDM BER vs. theory |
| `test_tdl.py` | tables normalised; delay scaling; in-band accuracy of the delay filters; interpolated vs. exact fading; Y = H·X; tap powers; Jakes correlation; frequency correlation; Rayleigh tail; fading link vs. expected errors |
| `test_receiver.py` | interpolation weights; exactness on flat and linearly varying channels; LS pilot error = N0/\|X\|²; SISO MMSE = ZF after bias removal; biased MMSE has lower MSE; receivers share one link |
| `test_lmmse.py` | valid correlations; closed forms; measured MSE = predicted MSE when the prior is true; time-filter limits; prior construction; genie < practical < LS on the link |
| `test_reproduce.py` | every config and README figure is in the manifest; reproduce runs end to end |

`pytest -m "not slow"` runs in about 20 s and is what CI runs on every push. `pytest` adds the full
sweeps with their acceptance checks (several minutes; the fading sweep dominates).

## Roadmap

- [x] QAM mapping and soft demapping, Monte Carlo engine, AWGN validation
- [x] OFDM numerology, resource grid, PDSCH DM-RS (38.211)
- [x] TDL-A / TDL-C fading with Jakes Doppler (38.901)
- [x] LS and LMMSE channel estimation from DM-RS, ZF / MMSE equalisation, model-mismatch study
- [ ] LDPC BG2 encoder, layered normalised min-sum decoder, rate matching (38.212), C++ core, fixed-point study
- [ ] 2×2 / 4×4 spatial multiplexing: MMSE and K-best / MMSE-SIC
- [ ] PSS timing and CFO estimation
- [ ] Memory-polynomial DPD (EVM / ACLR)
- [ ] Link adaptation with OLLA (38.214)

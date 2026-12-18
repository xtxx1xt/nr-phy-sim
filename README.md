# nr-phy-sim

A 5G NR physical-layer link-level simulator, written to 3GPP TS 38.211 / 38.212 / 38.214 / 38.901,
with digital mitigation of RF impairments. Every block is validated against closed-form theory or a
reference implementation, and the checks run in CI.

> Status: **Day 5.** QAM mapping and soft demapping, the Monte Carlo engine, NR numerology,
> PDSCH DM-RS, CP-OFDM, 38.901 TDL fading channels, and DM-RS-based LS channel estimation with
> ZF / MMSE equalisation are done and validated. LMMSE estimation, LDPC and MIMO follow.

## Results so far

| Check | Result |
|---|---|
| 38.211 QAM mapping, all 340 labels of QPSK–256QAM | exact match to the spec formulas |
| Uncoded BER in AWGN vs. exact theory (Cho & Yoon 2002), 34 points | worst gap **0.05 dB** (tolerance 0.2 dB) |
| CP lengths and slot timing, mu = 0..4 | every subframe exactly 1 ms in samples |
| Gold sequence (38.211 §5.2.1) | matches an independent bit-by-bit implementation |
| OFDM loopback without noise, mu = 0..2, up to 273 RB | EVM below −250 dB (numerically exact) |
| Full PDSCH slot (DM-RS + data) through CP-OFDM in AWGN, 33 points | worst gap **0.06 dB** from theory |
| TDL-A / TDL-C tables (38.901 Tables 7.7.2-1, 7.7.2-3) | rms delay spread 1.0000 as normalised in the spec |
| Tap-gain time correlation vs. Jakes J0(2π f_D τ) | max error 0.017 |
| Frequency correlation of H vs. Fourier transform of the PDP | max error 0.012 |
| Deep-fade tail, P(\|H\|² < x) vs. Rayleigh, x = 0.001 … 1, 10⁵ draws | within 2.1 standard deviations |
| Static channel within the CP, ideal CSI | Y = H·X to −274 dB |
| OFDM in TDL-C fading, ideal CSI: measured vs. expected BER for the drawn channels, 27 points | worst gap **0.08 dB** |
| LS channel estimate at the DM-RS vs. theory −SNR − 3 dB (3 dB DM-RS boost), 0–35 dB | within **0.03 dB** |
| LS from DM-RS vs. ideal CSI, TDL-C 100 ns, 3 km/h, 16QAM, at BER 10⁻² | **0.65 dB** (average in time) to 1.2 dB |
| Same at 160 km/h (f_D = 500 Hz) | linear-in-time tracking 2.7 dB; averaging and nearest hit a 5–7 % error floor |

![Uncoded QAM BER](docs/figures/ber_awgn.png)

The resource grid as generated: DM-RS type 1 for port 1000 on the even subcarriers of symbols 2 and 11.
With two CDM groups without data the odd subcarriers stay empty and the DM-RS is boosted by 3 dB
(38.214 Table 4.1-1); with one group they carry data.

![PDSCH resource grid](docs/figures/resource_grid.png)

### Fading channel (Day 4)

The TDL channel reproduces its definition: the power-delay profiles of TR 38.901, Jakes time
correlation, and a frequency correlation equal to the Fourier transform of the PDP (its 0.5 point is
the coherence bandwidth: about 5.5 MHz for TDL-C at 100 ns).

![TDL power-delay profiles](docs/figures/tdl_pdp.png)
![Time correlation](docs/figures/tdl_time_correlation.png)
![Frequency correlation](docs/figures/tdl_frequency_correlation.png)
![One channel realisation](docs/figures/tdl_channel_time_frequency.png)

With ideal CSI and a one-tap equaliser every resource element sees flat Rayleigh fading, so the BER
follows the Rayleigh average (solid) instead of the AWGN curve (dashed): about 10 dB per decade
instead of a waterfall.

![BER in TDL-C fading](docs/figures/ber_ofdm_fading.png)

### Channel estimation from DM-RS (Day 5)

LS at the pilots (H = Y / X), linear interpolation across subcarriers, then one of three ways to fill
the slot in time. All receivers run on the same slots, channels and noise, so the curves differ only
by algorithm.

![BER with estimated channel](docs/figures/ber_channel_estimation.png)
![Channel estimate NMSE](docs/figures/nmse_channel_estimation.png)

- **Slow channel:** the estimate is noise-limited. Averaging the two DM-RS symbols halves the noise,
  so it is the best option (0.65 dB from ideal CSI). The LS error at the pilots sits exactly on
  −SNR − 3 dB.
- **Fast channel:** the channel changes within the slot. Averaging and nearest-symbol copying cannot
  follow it and produce error floors; linear interpolation tracks it. At high SNR even the pilots
  stop improving, because Doppler-induced inter-carrier interference adds about −40 dB of error.
- This noise-versus-tracking trade-off is what LMMSE (Day 6) resolves using the channel statistics.
- For one stream, MMSE equalisation after removing its bias is identical to ZF (same SINR); the
  difference appears with MIMO.

**How the fading link is validated.** A slot holds only 3–4 independent fades (coherence bandwidth
~5 MHz against an 18 MHz signal), and at high SNR the errors come from rare deep fades, so the
simulated curve settles on the Rayleigh curve only slowly (±0.7 dB after 600 slots per point).
Instead of simulating for hours, each trial also computes the bit errors *expected* for the channel
it drew, Σ m·P_b,AWGN(|H|² E_b/N_0). Measured and expected errors share the channel draws, so their
difference carries only the noise randomness: they agree within 0.08 dB at every point. The fading
statistics themselves, including the deep-fade tail, are checked separately with 10⁵ channel draws.

## Setup (macOS Intel or Apple silicon, Linux)

On macOS with conda installed, `bash setup_mac.sh` does all of the following and also runs the tests.
By hand:

```bash
conda create -n nrsim python=3.11 -y      # or: python3.11 -m venv .venv && source .venv/bin/activate
conda activate nrsim
pip install -r requirements.txt           # pinned, same as CI
pip install -e .                          # editable install, provides the `nrsim` command
pytest -m "not slow"                      # fast suite, a few seconds
```

### Using Jupyter (e.g. from Anaconda)

Register the project environment as a kernel once, then pick **Python (nrsim)** in any notebook:

```bash
conda activate nrsim
pip install -r requirements-dev.txt
python -m ipykernel install --user --name nrsim --display-name "Python (nrsim)"
```

Start from `notebooks/01_quickstart.ipynb`. Notebooks import `nrsim` and call into it; the simulator
code itself stays in `src/nrsim/` so it is tested and reviewed like normal code. Clear outputs before
committing a notebook to keep diffs readable.

## Running experiments

```bash
nrsim list                                        # available experiments
nrsim run configs/awgn_ber.yaml --quick           # debugging run: stop rule x0.1
nrsim run configs/awgn_ber.yaml -j 0 --check      # full run on all cores; exit 1 if acceptance fails
nrsim run configs/awgn_ber.yaml --set seed=7 --set stop.target_errors=2000
```

Each run writes to its output directory:

- `results.csv`: one row per SNR point (errors, bits, BER/BLER, theory, gap in dB, trials, time)
- `summary.json`: acceptance check result
- `config_used.yaml`: the exact config, overrides included, for reproducibility
- a figure

## Design

```
src/nrsim/
  modulation.py      38.211 §5.1 QAM mapper; max-log / log-MAP demapper (per-axis, exact)
  nr/numerology.py   carrier: mu, RBs, FFT size, CP length of every symbol (38.211 §4, §5.3.1)
  nr/sequences.py    Gold sequence c(n) (38.211 §5.2.1)
  nr/dmrs.py         PDSCH DM-RS type 1, single symbol, ports 1000-1003 (38.211 §7.4.1.1)
  nr/pdsch.py        data RE mask and mapping, k first then l (38.211 §7.3.1.5-6)
  channel/tdl.py     TDL-A / TDL-C (38.901 §7.7.2): delay scaling, sum-of-sinusoids Jakes fading,
                     fractional-delay filters, time-varying convolution, ideal CSI
  receiver/          LS channel estimation from DM-RS with frequency / time interpolation;
                     ZF and MMSE one-tap equalisers
  ofdm.py            CP-OFDM modulation / demodulation with a unitary FFT
  metrics.py         EVM, NMSE
  theory.py          closed-form reference curves and the "gap in dB" metric
  channel/           AWGN (TDL in progress)
  sim/runner.py      Monte Carlo engine: error-count stopping, multiprocessing, seeded per point
  experiments/       one module per experiment: a trial function + run() + plot
  config.py          YAML configs with --set key=value overrides
  cli.py             `nrsim` command
configs/             one YAML per experiment
notebooks/           exploration and figures; import nrsim, no simulator logic here
tests/               unit tests per block + regression tests against theory
```

**Conventions** (used everywhere):

- Symbols have unit average energy; noise is CN(0, N0), so N0 = 10^(-Es/N0[dB]/10).
- The OFDM FFT is unitary, so noise of variance N0 per time sample is N0 per resource element:
  SNR always means Es/N0 per RE.
- Simplifications are listed at the top of each module (e.g. the bandwidth part starts at CRB 0;
  PDSCH mapping type A to the end of the slot).
- Fading channels have unit average power (E|H|² = 1), so average SNR per RE is still 1/N0. Each tap
  is a windowed-sinc fractional-delay filter with an 8-sample bulk delay (inside the CP), which
  appears in H as a linear phase, like an unknown propagation delay.
- Ideal CSI for a time-varying channel is the tap gains averaged over each symbol's FFT window;
  Doppler-induced inter-carrier interference is not in H and acts as extra noise.
- LLR = ln P(b=0|y) / P(b=1|y); positive favours 0; hard decision is `llr < 0`.
- Each SNR point draws from its own child of `SeedSequence(seed)`, so results are identical
  whether run on 1 core or 8.

**Stopping rule.** A point stops after `target_errors` errors (bit or block) or `max_trials`
trials. 100 errors gives roughly ±20 % relative accuracy at 95 % confidence; 1000 gives ±6 %.

## Testing

| Suite | What it checks |
|---|---|
| `test_modulation.py` | every label against the 38.211 formulas; Gray property; unit energy; per-axis demapper equals a brute-force 2-D demapper (max-log and log-MAP); closed-form QPSK LLR |
| `test_theory.py` | BER formula against textbook QPSK and 16QAM expressions; inverse and gap sign |
| `test_runner.py` | stopping rules, unbiased estimate, determinism across worker counts, config overrides |
| `test_awgn_regression.py` | simulated BER within 0.2 dB of theory for all modulations and both demappers; CLI end to end; full sweep (`slow`) |
| `test_numerology.py` | CP lengths per symbol and slot for mu = 0..4; 1 ms subframes; FFT sizes; DC subcarrier |
| `test_dmrs.py` | Gold sequence vs. bit-level reference; c_init; DM-RS positions table; comb offsets; absolute sequence index; QPSK values and 3 dB boost; OCC orthogonality; data RE counts |
| `test_ofdm.py` | lossless loopback; CP is the symbol tail; energy per symbol; subcarrier frequency; noise per RE; batched grids; PDSCH-over-OFDM BER vs. theory |
| `test_receiver.py` | interpolation weights; exactness on flat and linearly varying channels; LS pilot error = N0/\|X\|²; SISO MMSE = ZF after bias removal; biased MMSE has lower MSE; receivers share one link |
| `test_tdl.py` | tables normalised; delay scaling; in-band accuracy of the delay filters; interpolated vs. exact fading; Y = H·X; tap powers; Jakes correlation; frequency correlation; Rayleigh tail; fading link vs. expected errors |

CI (GitHub Actions) runs the fast suite and a `--quick` smoke run on every push and uploads the figure.
`pytest` alone also runs the slow full sweeps (a few minutes on two cores; the fading sweep dominates).

## Roadmap

- [x] QAM mapping / soft demapping, Monte Carlo engine, AWGN validation
- [x] OFDM numerology, resource grid, DMRS (38.211)
- [x] TDL-A/C channels with Doppler (38.901)
- [x] LS channel estimation from DM-RS, ZF / MMSE equalisation
- [ ] LMMSE channel estimation, model-mismatch study
- [ ] LDPC BG2 encoder, layered normalised min-sum decoder, rate matching (38.212), C++ core, fixed-point study
- [ ] 2×2 / 4×4 spatial multiplexing: MMSE and K-best / MMSE-SIC
- [ ] PSS timing and CFO estimation
- [ ] Memory-polynomial DPD (EVM / ACLR)
- [ ] Link adaptation with OLLA (38.214)

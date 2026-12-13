# nr-phy-sim

A 5G NR physical-layer link-level simulator, written to 3GPP TS 38.211 / 38.212 / 38.214 / 38.901,
with digital mitigation of RF impairments. Every block is validated against closed-form theory or a
reference implementation, and the checks run in CI.

> Status: **Day 3.** QAM mapping and soft demapping, the Monte Carlo engine, NR numerology,
> PDSCH DM-RS and CP-OFDM are done and validated. Channel models, estimation, LDPC and MIMO follow.

## Results so far

| Check | Result |
|---|---|
| 38.211 QAM mapping, all 340 labels of QPSK–256QAM | exact match to the spec formulas |
| Uncoded BER in AWGN vs. exact theory (Cho & Yoon 2002), 34 points | worst gap **0.05 dB** (tolerance 0.2 dB) |
| CP lengths and slot timing, mu = 0..4 | every subframe exactly 1 ms in samples |
| Gold sequence (38.211 §5.2.1) | matches an independent bit-by-bit implementation |
| OFDM loopback without noise, mu = 0..2, up to 273 RB | EVM below −250 dB (numerically exact) |
| Full PDSCH slot (DM-RS + data) through CP-OFDM in AWGN, 33 points | worst gap **0.06 dB** from theory |

![Uncoded QAM BER](docs/figures/ber_awgn.png)

The resource grid as generated: DM-RS type 1 for port 1000 on the even subcarriers of symbols 2 and 11.
With two CDM groups without data the odd subcarriers stay empty and the DM-RS is boosted by 3 dB
(38.214 Table 4.1-1); with one group they carry data.

![PDSCH resource grid](docs/figures/resource_grid.png)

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

CI (GitHub Actions) runs the fast suite and a `--quick` smoke run on every push and uploads the figure.
`pytest` alone also runs the slow full sweeps (about 25 s on two cores).

## Roadmap

- [x] QAM mapping / soft demapping, Monte Carlo engine, AWGN validation
- [x] OFDM numerology, resource grid, DMRS (38.211)
- [ ] TDL-A/C channels with Doppler (38.901)
- [ ] LS / LMMSE channel estimation, ZF / MMSE equalisation, model-mismatch study
- [ ] LDPC BG2 encoder, layered normalised min-sum decoder, rate matching (38.212), C++ core, fixed-point study
- [ ] 2×2 / 4×4 spatial multiplexing: MMSE and K-best / MMSE-SIC
- [ ] PSS timing and CFO estimation
- [ ] Memory-polynomial DPD (EVM / ACLR)
- [ ] Link adaptation with OLLA (38.214)

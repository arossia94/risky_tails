# Risky Tails

A comparison of one-day-ahead lower-tail risk forecasts on daily equity returns, using classical
statistical and machine-learning methods.

**Status: work in progress.** The methods, the backtest and a performance pass are done, and an independent
statistical review of the results is under way. The written report (`.md`, `.tex`, `.pdf`) and a dashboard
notebook (`notebooks/overview.ipynb`) come next. Until then the numbers in `reports/backtest/` are
preliminary.

## Data
[TroveLedger](https://huggingface.co/datasets/Traders-Lab/TroveLedger) (Hugging Face, CC BY-NC-SA 4.0;
Yahoo Finance via yfinance), daily split- and dividend-adjusted closes, pinned to a fixed dataset
revision (`tailrisk.data.REVISION`). Raw data is downloaded into `data/` and is not committed.

```
python -m tailrisk.data download --symbols KO PG ...
python -m tailrisk.data inspect
```

Universe and period (`src/tailrisk/config.py`): 14 US large caps from 1980, QQQ from 1999, and 5 DAX
names from 1996-98, through 2026-11-13. Daily log returns, rolling window of 1000 days, levels
alpha = 1%, 2.5% and 5%.

## Measures to compare
1. **VaR**: historical simulation, Gaussian, Student-t.
2. **ES (CVaR)**: the same estimators.
3. **HDI-VaR**: the alpha-level VaR is the lower end of the `1 - 2 alpha` highest-density region of the
   predictive return distribution (empirical shortest interval and KDE region). It equals the usual VaR
   for a symmetric unimodal density, and departs from it under asymmetry or multimodality. This is a new
   method proposed in this repo. Its control, `kde_quantile`, is the plain alpha-quantile of the same KDE:
   comparing the two separates the effect of the highest-density construction from that of the smoothing.
4. **Quantile CNN**: Petneházi, [arXiv:1908.07978](https://arxiv.org/abs/1908.07978), trained on one
   symbol at a time. `qcnn` trains on up to 2500 days; `qcnn_w1000` on the same 1000 days as the others.

Each method is an independent module on a common rolling engine; the contract is in
[docs/engine_spec.md](docs/engine_spec.md), and each method has a plain-language explainer in
[docs/methods/](docs/methods/).

## Evaluation
Rolling out-of-sample forecasts, scored with Kupiec (unconditional coverage), Christoffersen
(independence), pinball loss, Diebold-Mariano, and the Fissler-Ziegel (FZ0) loss for VaR and ES jointly.
The HDI-VaR is scored at its nominal alpha like any VaR, and its own implied level is reported next to it,
with a coverage test against that level. What each test checks, and how to read the tables, is in
[docs/methods/backtesting.md](docs/methods/backtesting.md).

```
python -m tailrisk.run --n-jobs 6   # forecasts in reports/forecasts/, tables in reports/backtest/
```

The full run (20 symbols, 7 methods) takes a few hours on a laptop, most of it training the CNNs; `--n-jobs`
runs symbols in parallel with identical results. All randomness is seeded, so a rerun on CPU gives the same
forecasts bit for bit.

## Repository layout
| Path | Contents |
|---|---|
| `src/tailrisk/engine/` | rolling engine: windows, refits, seeding, alignment |
| `src/tailrisk/methods/` | one module per method (`historical`, `parametric`, `hdi`, `qcnn`) |
| `src/tailrisk/backtest.py`, `run.py` | tests, scores and the command-line run |
| `docs/` | engine contract, method explainers, performance log |
| `tests/` | unit tests, and golden forecasts that pin the outputs for performance work |
| `benchmarks/` | timing and golden-output scripts |

## Install
Python 3.12 with [uv](https://docs.astral.sh/uv/):

```
uv venv --python 3.12
uv pip install --python .venv -e ".[dev]"     # add the dl extra (torch) for the CNN
.venv\Scripts\python -m pytest
```

## License and attribution
The code is under the MIT License ([LICENSE](LICENSE)). The data comes from TroveLedger under
CC BY-NC-SA 4.0, and the data-derived files in this repository (`tests/golden/`, `reports/backtest/`,
`reports/review_checks/out/`, `reports/seeds/`) are distributed under the same license: non-commercial use
only, with attribution, and share-alike. Raw prices are not redistributed; download them with `tailrisk.data`.

## Authorship

Developed by Dr. Alejo Nahuel Rossia, with the help of Claude Code.

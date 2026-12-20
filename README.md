# Risky Tails

In this repo, I compare one-day-ahead lower-tail risk forecasting methods on daily equity returns.
I include **classical statistical and machine-learning methods.**
The repository has been built with Agentic AI coding (Claude Code) under my close supervision.

**Results:** the report ([Markdown](reports/report.md), [PDF](reports/report.pdf)) and the dashboard notebook
([notebooks/overview.ipynb](notebooks/overview.ipynb)). An independent statistical review of the code and of
the report's claims is in [reports/review.md](reports/review.md). The report is rebuilt from the saved
outputs with `python -m tailrisk.report` (needs the `report` extra and the forecasts in `reports/forecasts/`).

## Data


**Source:** [TroveLedger](https://huggingface.co/datasets/Traders-Lab/TroveLedger) (Hugging Face, CC BY-NC-SA 4.0;
Yahoo Finance via yfinance), daily split- and dividend-adjusted closes, pinned to a fixed dataset
revision (`tailrisk.data.REVISION`) to ensure reproducibility. The data is not committed but can be downloaded following the section [Reproducing the results](#reproducing-the-results). The source has rows that are forward-filled on exchange holidays, but these are dropped when the data is loaded to avoid an artificial reduction of volatility.

**Universe and period (`src/tailrisk/config.py`):** 14 US large caps from 1980, QQQ from 1999, and 5 DAX
names from 1996-98, through 2026-11-13. Daily log returns, rolling window of 1000 days, levels
of $\alpha$ = 1%, 2.5% and 5%.

## Measures to compare
1. **VaR**: Value at Risk computed via historical simulation, Gaussian, Student-t techniques.
2. **ES (CVaR)**: Conditional Value at Risk (aka Expected Shortfall) computed from the same estimators.
3. **HDI-VaR**: the alpha-level VaR is the lower end of the $1 - 2\, \alpha $ highest-density interval (HDI, aka highest-density region HDR) of the
   predicted return distribution. It equals the usual VaR
   for a symmetric unimodal density, and departs from it under asymmetry or multimodality. This is a new
   method proposed in this repo. Its control, `kde_quantile`, is the plain $\alpha$-quantile of the same KDE:
   comparing the two separates the effect of the highest-density construction from that of the smoothing.
4. **Quantile CNN**: Implementation of the Convolutional Neural Network proposed by Petneházi, [arXiv:1908.07978](https://arxiv.org/abs/1908.07978), trained on one
   symbol at a time. `qcnn` trains on up to 2500 days; `qcnn_w1000` on the same 1000 days as the others.

Each method is an independent module on a common rolling engine; the contract is in
[docs/engine_spec.md](docs/engine_spec.md), and each method has a plain-language explainer in
[docs/methods/](docs/methods/).

## Evaluation
Rolling out-of-sample forecasts, scored with Kupiec (unconditional coverage), Christoffersen
(independence), pinball loss, Diebold-Mariano, and the Fissler-Ziegel (FZ0) loss for VaR and ES jointly.
Violation rates get two intervals: the usual binomial (Wilson) one, and a block-bootstrap one that allows
for violations clustering in time and coinciding across stocks. Likewise, Diebold-Mariano comes in two
versions: the usual Newey-West one, and an equal-weighted cosine version that stays valid when the loss
differences depend on volatility regimes lasting months or years.
The HDI-VaR is scored at its nominal $\alpha$ like any VaR, and its own implied level is reported next to it,
with a coverage test against that level. What each test checks, and how to read the tables, is in
[docs/methods/backtesting.md](docs/methods/backtesting.md).

## Repository layout
| Path | Contents |
|---|---|
| `src/tailrisk/engine/` | rolling engine: windows, refits, seeding, alignment |
| `src/tailrisk/methods/` | one module per method (`historical`, `parametric`, `hdi`, `qcnn`) |
| `src/tailrisk/backtest.py`, `run.py` | tests, scores and the command-line run |
| `src/tailrisk/explorer/` | interactive page: pick a window, see every method's next-day forecast |
| `docs/` | engine contract, method explainers, performance log |
| `tests/` | unit tests, and golden forecasts that pin the outputs for performance work |
| `benchmarks/` | timing and golden-output scripts |

## Reproducing the results
Commands are for Windows; on Linux or macOS use `.venv/bin/python` instead of `.venv\Scripts\python`.

1. **Install** Python 3.12 and the package with [uv](https://docs.astral.sh/uv/). The `dl` extra (PyTorch)
   is needed only for the CNN:

   ```
   uv venv --python 3.12
   uv pip install --python .venv -e ".[dev,dl]"
   ```

2. **Download the data** for the project's 20 symbols, defined in `config.UNIVERSE`, a few MB from Hugging Face, no
   account needed. The files go to `data/raw/`, together with the dataset's license:

   ```
   .venv\Scripts\python -m tailrisk.data download --universe
   ```

   `--symbols KO PG ...` downloads chosen symbols instead, and `--index SPX` (or `DAX`, `FTSE`, ...) the
   constituents of an index list.

3. **Check the data** (optional). This writes a coverage table to `reports/data_coverage.csv`: history
   length, gaps, zero returns and the number of forward-filled rows dropped per symbol.

   ```
   .venv\Scripts\python -m tailrisk.data inspect
   ```

4. **Run the tests.** Tests that need data are skipped until it is downloaded.

   ```
   .venv\Scripts\python -m pytest
   ```

5. **Run the backtest.** Forecasts go to `reports/forecasts/` (not committed) and the tables to
   `reports/backtest/`:

   ```
   .venv\Scripts\python -m tailrisk.run --n-jobs 6
   ```

   The full run (20 symbols, 8 methods) takes a few hours on a laptop, most of it training the CNNs.
   `--n-jobs` runs symbols in parallel with identical results, and `--methods` / `--symbols` restrict the
   run. All randomness is seeded, so a rerun on CPU gives the same forecasts bit for bit.

## Exploring a window interactively
With the data downloaded, this opens a local page in the browser:

```
.venv\Scripts\python -m tailrisk.explorer
```

Pick a symbol and drag a window over its history. The page shows the returns in the window, each method's
VaR and ES for the next day with the return distribution behind them, and how the forecasts fare over the days
that follow. The forecasts are computed on request by the methods in this repo, so any window from 100 to 2500 days
works. The CNNs are the exception: they predict quantiles without a distribution, and the page shows their
saved backtest forecasts (`reports/forecasts/`, from step 5 above), which do not depend on the chosen window.

## License and attribution
The code is under the MIT License ([LICENSE](LICENSE)). The data comes from TroveLedger under
CC BY-NC-SA 4.0, and the data-derived files in this repository (`tests/golden/`, `reports/backtest/`,
`reports/review_checks/out/`, `reports/seeds/`, `reports/figures/`, `reports/report.*`,
`notebooks/overview.ipynb`) are distributed under the same license: non-commercial use
only, with attribution, and share-alike. Raw prices are not redistributed; download them with `tailrisk.data`.

## Authorship

Developed by Dr. Alejo Nahuel Rossia, with the help of Claude Code.

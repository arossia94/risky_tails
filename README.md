# Risky Tails

A comparison of one-day-ahead lower-tail risk forecasts on daily equity returns, using classical
statistical and machine-learning methods (private, work in progress).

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
   method proposed in this repo.
4. **Quantile CNN**: Petneházi, [arXiv:1908.07978](https://arxiv.org/abs/1908.07978), trained on one
   symbol at a time. `qcnn` trains on up to 2500 days; `qcnn_w1000` on the same 1000 days as the others.

Each method is an independent module on a common rolling engine; the contract is in
[docs/engine_spec.md](docs/engine_spec.md), and each method has a plain-language explainer in
[docs/methods/](docs/methods/).

## Evaluation
Rolling out-of-sample forecasts, scored with Kupiec (unconditional coverage), Christoffersen
(independence), pinball loss, Diebold-Mariano, and the Fissler-Ziegel (FZ0) loss for VaR and ES jointly.
The HDI-VaR is scored at its nominal alpha like any VaR, and its own implied level is reported next to it.

```
python -m tailrisk.run            # forecasts and backtest tables in reports/backtest/
```

## Install
Python 3.12 with [uv](https://docs.astral.sh/uv/):

```
uv venv --python 3.12
uv pip install --python .venv -e ".[dev]"     # add the dl extra (torch) for the CNN
.venv\Scripts\python -m pytest
```

## License and attribution
The data comes from TroveLedger under CC BY-NC-SA 4.0. Any derived data published from this project
must stay non-commercial and share-alike, with attribution.

## Authorship

Developed by Dr. Alejo Nahuel Rossia, with the help of Claude Code.

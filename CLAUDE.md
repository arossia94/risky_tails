# risky_tails

A portfolio project showcasing probability skills on a financial risk task: compare lower-tail risk
forecasts on daily equity returns. The repository is public; keep it presentable.

## Scope
Compare one-day-ahead risk from:
1. **VaR**: historical simulation, Gaussian, Student-t
2. **ES / CVaR**: the same estimators
3. **HDI bound**: the lower end of the highest-density region of the predictive return distribution
   (empirical shortest interval and KDE region). The author's hypothesis is that it picks up lower-tail modes.
   Control: `kde_quantile`, the plain alpha-quantile of the same KDE (2026-12-08).
4. **Quantile CNN**: Petneházi, [arXiv:1908.07978](https://arxiv.org/abs/1908.07978)

Evaluation: rolling out-of-sample forecasts scored with Kupiec, Christoffersen, pinball loss,
Diebold-Mariano and the Fissler-Ziegel loss. Violation rates get a Wilson and a circular block-bootstrap
interval (Politis-White block length), side by side (2026-12-09). Diebold-Mariano gets an equal-weighted
cosine version (B = 16, t reference) next to Newey-West (2026-12-10).

Deliverables: the `tailrisk` package, a report in `.md`, `.tex` and `.pdf` built from one source, and a
self-explanatory dashboard notebook (`notebooks/overview.ipynb`).

Out of scope for now (possible later extensions, introduced step by step because the author is still
learning them): EVT, GARCH and filtered historical simulation, copulas, portfolio Monte Carlo, ES
backtests, credit-default models.

## Decisions (signed off by the author; do not change without asking)
- **Data**: TroveLedger (`Traders-Lab/TroveLedger` on Hugging Face, CC BY-NC-SA 4.0, Yahoo Finance via
  yfinance), daily, split- and dividend-adjusted closes, pinned to the commit in `tailrisk.data.REVISION`.
  Rows the source forward-filled (zero volume, unchanged close: mostly DAX holidays) are dropped (2026-12-08).
- **Universe and period**: `src/tailrisk/config.py`. That's 14 US large caps from 1980, QQQ, and 5 DAX
  names from 1996-98, through 2026-11-13. Daily log returns, window 1000, alphas 1% / 2.5% / 5%.
- **HDI-VaR** (revised by the author on 2026-11-22): the HDI-VaR at level alpha is the lower end of the HDI
  with mass `1 - 2 alpha` (5% VaR maps to the 90% HDI). For a symmetric unimodal density it equals the
  alpha-quantile; departures measure asymmetry or multimodality. The mass below the bound is in `[0, 2 alpha]`.
  It is scored at the nominal alpha like any VaR, and its empirical violation rate is reported.
- **Quantile CNN** (2026-12-03): trains on one symbol at a time (the paper's single-stock variant; cross-asset
  training is out of scope, and the report says so). The training window grows from 1000 to a maximum of 2500
  days, then rolls; forecasts start on the same date as the other methods. The 1000-day version is kept as
  `qcnn_w1000`. The report states that `qcnn` sees more history than the other methods.
- **Architecture**: every risk method is an independent module on a common engine (see below).

## Architecture and rules
The full contract is in `docs/engine_spec.md`. Read it before touching methods, the engine or the backtest.
- `tailrisk.engine` owns rolling, refitting, seeding, alignment and I/O. A method (`tailrisk.methods.*`)
  implements only `fit` / `predict` (plus an optional vectorized `forecast_windows`) and never sees the
  full series.
- Method modules import only `tailrisk.engine.base` and numerical libraries, never each other, `data` or
  `config`. `tests/test_independence.py` enforces this.
- Sign convention: VaR and ES are positive losses in log-return units. A violation is `r_t < -VaR_t`.
- Determinism: all randomness comes from the engine-provided `rng`. Same inputs give bit-identical output on CPU.
- Figures come only from `tailrisk.plots`, shared by the notebook and the report. Numbers in the report
  are generated from `reports/backtest/*.csv`, never typed by hand.
- Performance changes must reproduce the golden outputs (`tests/golden/`) and come with a timed,
  explained log entry in `docs/performance.md`.
- Each method gets a plain-language explainer in `docs/methods/`, written for the author: strong in
  probability, new to risk management.

## Team workflow
Subagents are defined in `.claude/agents/`. Phase 1 runs in parallel: estimators, hdi, qcnn, backtest.
Phase 2: perf-engineer. Phase 3: reviewer (audit), then reporter, then reviewer (claims check).
- The author reviews agent instructions before any agent is launched.
- Agents edit only the files they own; shared files (`engine/`, `config.py`, `data.py`,
  `methods/__init__.py`, `docs/engine_spec.md`, this file) belong to the coordinator.
- Agents never commit. The coordinator reviews and commits, one logical change per commit.

## Environment
- Windows. Use the project venv (Python 3.12, managed with uv): `.venv\Scripts\python`.
  The system default Python is 3.9 and too old.
- Install: `uv pip install --python .venv -e ".[dev]"`; extras `dl` (torch) and `report`.
- Tests: `.venv\Scripts\python -m pytest`.
- Data: `python -m tailrisk.data download --symbols ...` / `--index SPX`, and `python -m tailrisk.data inspect`.
  Raw data lives in `data/` and is gitignored. Never commit data. The TroveLedger license requires
  attribution, and any derived data published must stay non-commercial and share-alike.
- LaTeX: MiKTeX (`latexmk`, `pdflatex`) is installed. Pandoc is not; use `pypandoc-binary`. `gh` is not installed.
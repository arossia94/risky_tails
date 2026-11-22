# Engine and method specification

This is the contract every risk method, the backtest, the notebook and the report are written against.

## Architecture
```
tailrisk/
  data.py          TroveLedger loader (pinned revision)
  config.py        universe, period, alphas, window, seed (signed off; read-only)
  engine/          common engine: shared by every method
    base.py        RiskModel interface + validate_output
    core.py        rolling loop, refit schedule, seeding, fast path, I/O
  methods/         one independent module per method family
    historical.py  parametric.py  hdi.py  qcnn.py
  backtest.py      coverage tests and scoring rules
  run.py           CLI: data -> engine -> forecasts -> backtest tables
  plots.py         figure functions shared by the notebook and the report
  report/          report sources and build (md -> tex -> pdf)
notebooks/overview.ipynb   the self-explanatory dashboard
```
**Modularity rules**
- A method module imports only `tailrisk.engine.base`, numpy, scipy and pandas (plus torch for `qcnn`).
  It never imports another method, `data`, `config`, or the backtest. `tests/test_independence.py`
  enforces this.
- A method never sees a full return series. It sees only the arrays the engine passes to `fit` and
  `predict`, which end strictly before the forecast date. Lookahead is impossible by construction.
- Everything that is not the estimator itself (rolling, refit schedule, seeding, alignment, output
  layout, saving) lives in the engine. Do not reimplement it inside a method.
- Methods are registered as import strings in `tailrisk/methods/__init__.py` (pre-filled; read-only).

## Data
- Daily **log returns** of TroveLedger adjusted closes (split- and dividend-adjusted), one symbol at a time:
  `data.log_returns(data.load_prices([sym])[sym]).loc[config.START:config.END]`. Never forward-fill.
- The dataset is pinned to one commit (`data.REVISION`).

## Sign convention
- `VaR_alpha(t) = -q_alpha(r_t | F_{t-1})`, a positive loss in log-return units.
- `ES_alpha(t) = -E[r_t | r_t <= q_alpha, F_{t-1}]`, so `ES >= VaR`.
- **Violation** on day t: `r_t < -VaR_alpha(t)`.

## The RiskModel interface (`engine/base.py`)
```python
class RiskModel(ABC):
    name: str
    measures: tuple[str, ...]        # subset of ("var", "es"); "var" mandatory
    refit_every: int = 1             # default refit period (days)
    train_window: int | None = None  # len of array given to fit (None = engine window)
    lookback: int | None = None      # len of array given to predict (None = engine window)

    def fit(self, train: np.ndarray, rng: np.random.Generator) -> Any: ...
    def predict(self, params, recent: np.ndarray, alphas) -> dict[(measure, alpha), float]: ...
    def forecast_windows(self, windows: np.ndarray, alphas) -> dict | None:  # optional fast path
        return None
```
- **Hyperparameters** go in `__init__` (e.g. bandwidth rule, grid size, network size) with documented
  defaults. Instances must be stateless across `forecast` calls: everything learned lives in `params`.
- **fit** receives the `train_window` returns before the refit date (oldest first). All randomness
  comes from `rng`, which the engine derives from `(config.SEED, symbol, refit index)`. Torch code seeds a
  `torch.Generator` from `rng.integers(2**63)`.
- **predict** receives the last `lookback` returns before the forecast date and returns one float per
  `(measure, alpha)`.
- **forecast_windows** is an optional vectorized path, used by the engine when the model refits daily
  and uses the full window. It receives all daily windows at once, shape `(n_days, window)`, and must
  return results identical to the loop (`engine.check_fast_path` asserts this). Phase 1 agents may add it
  when it is the natural implementation. Otherwise it is the performance engineer's job.

## Engine (`engine/core.py`)
- `EngineConfig(window, alphas, seed, refit_every=None, use_fast_path=True)`. `refit_every=None` uses the
  model's default.
- `forecast(model, returns, cfg, symbol)` gives a frame with index `returns.index[window:]` and columns
  `MultiIndex[(measure, alpha)]`. The row for date t uses `returns[:t]` only.
- `run_many(models, returns_by_symbol, cfg, out_dir)` writes `out_dir/<symbol>/<model>.parquet` with
  flattened columns (`var_0.01`); `unflatten` restores them.
- Defaults: `config.WINDOW = 1000`, `config.ALPHAS = (0.01, 0.025, 0.05)`, `config.SEED`.
- Shared files (`engine/*`, `config.py`, `data.py`, `methods/__init__.py`, this spec) are owned by the
  coordinator. If one blocks you or looks wrong, stop and report instead of editing it.

## Contract checks every method's tests must include
1. `validate_output(forecast(...), returns, window, model.measures, alphas)` on synthetic data and on one
   real symbol (skip if the data is not downloaded). It checks index, columns, finiteness, VaR
   non-increasing in alpha, and ES >= VaR.
2. Determinism: two runs give identical output.
3. If `forecast_windows` is defined: `check_fast_path`.
4. Known-answer tests specific to the method.

## HDI bound (decided by the author)
- The bound at level `alpha` is the **lower end of the highest-density region with mass `m = 1 - alpha`**
  of the predictive return distribution. A 5% VaR is compared with the 95% HDI.
- It is reported in the `"var"` column as `-lower_bound`, so the backtest treats it like any VaR. It is not
  a tail quantile: for a symmetric unimodal density the 95% HDI lower bound equals the 2.5% quantile. The
  backtest reports its empirical violation rate next to `alpha` and does not assume they match.
- If the region is a union of disjoint intervals (multimodal density), the bound is the lowest endpoint.

## Outputs
- Forecasts: `reports/forecasts/<symbol>/<method>.parquet`
- Backtest tables: `reports/backtest/*.csv`
- Figures: `reports/figures/` (generated by `tailrisk.plots`; never hand-made)
- Report: `reports/report.md`, `reports/report.tex`, `reports/report.pdf` (built by `python -m tailrisk.report`)
- Method explainers for the author: `docs/methods/<topic>.md`

## Working rules
- Run tests with `.venv\Scripts\python -m pytest`. Each agent edits only the files it owns. Do not commit;
  the coordinator reviews and commits.

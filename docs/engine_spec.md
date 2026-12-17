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
- A method module imports only `tailrisk.engine.base`, `numpy`, `scipy` and `pandas` (plus `torch` for `qcnn`).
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
- Rows the source forward-filled are dropped (`data.stale_rows`: zero volume and a close price equal to the previous
  one). They are due to exchange holidays: 80-113 per DAX name, mostly Frankfurt holidays, and one each for IBM,
  MO and AXP since 1980. Including them would artificially reduce the volatility and the violation rates.
- The dataset is pinned to one commit (`data.REVISION`).

## Sign convention
- `VaR_alpha(t) = -q_alpha(r_t | F_{t-1})`, a positive loss in log-return units.
- `ES_alpha(t) = -E[r_t | r_t <= q_alpha, F_{t-1}]`, so `ES >= VaR`.
- **Violation** on day t: `r_t < -VaR_alpha(t)`.

## The RiskModel interface (`engine/base.py`)
```python
class RiskModel(ABC):
    name: str
    measures: tuple[str, ...]        # subset of ("var", "es", "level"); "var" mandatory
    refit_every: int = 1             # default refit period (days)
    train_window: int | None = None  # max len of array given to fit (None = engine window)
    lookback: int | None = None      # len of array given to predict (None = engine window)

    def fit(self, train: np.ndarray, rng: np.random.Generator) -> Any: ...
    def predict(self, params, recent: np.ndarray, alphas) -> dict[(measure, alpha), float]: ...
    def forecast_windows(self, windows: np.ndarray, alphas) -> dict | None:  # optional fast path
        return None
```
- **Hyperparameters** go in `__init__` (e.g. bandwidth rule, grid size, network size) with documented
  defaults. Instances of the model must be stateless across `forecast` calls. What is learned through
  `model.fit(...)` is passed to `model.predict(...,params=...,...)` via the option `params`. This avoids
  possible leakages and overwrites between symbols and windows. It also makes it more parallel-friendly.
- **No lookahead.** The forecast for day `t` is built only from returns that end on day `t - 1`: every 
  slice the engine passes ends at `t`, exclusive, so the real return at `t`, `r[t]`, itself is never seen. 
  This holds for `fit`, `predict` and `forecast_windows`. `tests/test_engine.py` checks it: it changes 
  the returns from day `t` on and asserts that all forecasts up to day `t` stay identical 
  (`test_no_lookahead`, `test_no_lookahead_with_long_train_window`).
- **fit** is called on refit days and receives `r[max(0, t - train_window) : t]`, oldest first: at most
  `train_window` returns, all before day `t`.
  - Forecasts start at `t = window`, so the first `window` returns are history only, and the first fit gets
    exactly `window` returns.
  - `train_window` is a maximum. If it exceeds `window` (the CNN: 2500 against 1000), the training set grows
    by one return per day, from `window` to `train_window`, and then rolls at that length. Its last element 
    is always `r[t - 1]`.
  - With `refit_every > 1`, the parameters fitted at day `t0` serve days `t0` to `t0 + refit_every - 1`. They
    become older, never newer, than the forecast date.
  - Forecasts start at `returns.index[window]` for all methods.
- **predict** receives the last `lookback` returns before the forecast date, `r[t - lookback : t]`, and returns
  one float per `(measure, alpha)`. `lookback` may not exceed `window`, so the first forecast already has its
  full lookback.
- **Randomness** comes only from `rng`, which the engine derives from `(config.SEED, symbol, refit index)`.
  Torch code seeds a `torch.Generator` from `rng.integers(2**63)`.
- **forecast_windows** is an optional vectorized path, used by the engine when the model refits daily
  and uses the full window. It receives all daily windows at once, shape `(n_days, window)`, and must
  return results identical to the loop (`engine.check_fast_path` asserts this). 

## Engine (`engine/core.py`)
The engine takes a `RiskModel` and a return series to output daily out-of-sample forecasts. The call chain is
`run.py` -> `run_many` -> `forecast` -> `model.fit` / `model.predict`. The saved forecasts then feed
`backtest.py`, the report and the notebook.
- **`EngineConfig(window, alphas, seed, refit_every=None, use_fast_path=True)`**: holds the settings for
  one run that are the same for every method and symbol. `run.py` builds it once from `config.py` and passes
  it to every engine call. Settings specific to one method (hyperparameters, `train_window`, `lookback`)
  live on the model instead. `refit_every=None` uses the model's default.
- **`forecast(model, returns, cfg, symbol="")`**: the rolling loop for one model on one symbol, and the
  only place where a method meets data. It calls `fit` on refit days and `predict` every day, or
  `forecast_windows` when the fast path applies. Returns a frame with index `returns.index[window:]` and
  columns `MultiIndex[(measure, alpha)]`. The row for date t uses `returns[:t]` only. `symbol` is used
  only to derive the random streams.
- **`run_many(models, returns, cfg, out_dir=None, n_jobs=1)`**: the batch driver. It calls `forecast` for
  every (symbol, model) pair and saves each result; `run.py` uses it to fill `reports/forecasts/`.
  Returns `{(symbol, model): frame}`. If `out_dir` is given, it also writes
  `out_dir/<symbol>/<model>.parquet` with flattened columns. With `n_jobs > 1` the pairs run in worker
  processes, with identical results.
- **`flatten` / `unflatten`**: convert column names between the `(measure, alpha)` layout used in memory
  and the flat `var_0.01` names used for parquet and CSV files. `run_many` flattens before writing.
  Every reader of saved forecasts (`run.rebuild_tables`, `report/loaders.py`) unflattens after reading.
- **`check_fast_path(model, returns, cfg, rtol=0.0)`**: a test helper. It runs `forecast` once with
  `forecast_windows` and once with the plain `fit`/`predict` loop, and asserts that the two outputs agree
  (bit for bit by default). A method's tests call it to prove that its vectorized shortcut changes
  nothing (contract check 3 below).
- Defaults: `config.WINDOW = 1000`, `config.ALPHAS = (0.01, 0.025, 0.05)`, `config.SEED`.
- Shared files (`engine/*`, `config.py`, `data.py`, `methods/__init__.py`, this spec) are owned by the
  coordinator. If one blocks you or looks wrong, stop and report instead of editing it.


## Contract checks every method's tests must include
1. `validate_output(forecast(...), returns, window, model.measures, alphas)` on synthetic data and on one real symbol. It checks index, columns, finiteness, VaR non-increasing in alpha, and ES >= VaR.
2. Determinism: two runs give identical output.
3. If `forecast_windows` is defined: `check_fast_path`.
4. Known-answer tests specific to the method.

## HDI bound
- The **HDI-VaR** at level `alpha` is the **lower end of the highest-density region with mass
  `m = 1 - 2 alpha`** of the predictive return distribution. A 5% VaR is compared with the 90% HDI. Requires `alpha < 0.5`. We use this definition since we adopt the standard HDI definition of  a closed interval, instead of modifying it to be one-sided and open on $+\infty$.
- It is reported in the `"var"` column as `-lower_bound`. For a symmetric unimodal density it equals the
  alpha-quantile exactly; for a skewed or multimodal one it does not. The predictive mass below the bound
  always lies in `[0, 2 alpha]` (the region excludes mass `2 alpha` in total).
- It is scored at the nominal `alpha` with the same tests and losses as every other VaR. The backtest also
  reports its empirical violation rate and does not assume it equals `alpha`.
- **Implied level**: HDI methods also report the measure `"level"`, the
  model's own predicted probability mass contained by returns below the bound, `P(r < lower_bound)`, per day and per `alpha`. For EmpiricalHDI, this is the share of window points below the bound. For KDE-HDI, it is the KDE CDF at the bound. It lies in `[0, 2 alpha]`. The backtest uses it as a diagnostic: the mean implied level, the expected violation count `sum_t level_t`, and a coverage test of the realized violations against these time-varying levels.
- If the HDI is a union of disjoint intervals (multimodal density), the VaR is defined from the lowest endpoint.
- **Ordering of the empirical HDI**. In a finite sample with `n` points, computing the HDI from the plain shortest interval that holds the required mass leads to an HDI that is not nested across masses for finite n, i.e. a lower credibility level (probability mass held) HDI might not be contained within an HDI with higher credibility level. In terms of VaR, this would give a VaR that is not monotonous with the probability, i.e. it can regress as the probability level increases. This is a finite sample  effect that occurs in $\sim 0.1\%$ of cases with 1000 samples from a `t3` (3-degrees-of-freedom Student-t distribution) synthetic data window. Instead of using a larger window as the fix, since it is fixed for all methods, we enforce nested intervals for the EmpiricalHDI method: each searched inside a previous, larger one. This yields a monotone behavior at any n as long as several levels of VaR are requested in simultaneous. KDEHDI is nested by construction.
- **Point count of the Empirical HDI**: the number of sample points $k$ to be held inside the HDI is chosen as $k = \text{ceil}(m\, n)$, where $m=1-2\alpha$ is the probability mass of the HDI and $n$ is the total number of returns in the window. This differs from `arviz`'s choice, `floor(m n) + 1`. Our choice excludes exactly $2 \alpha\, n$ points, so the implied level is centred on $\alpha$ in the symmetric case; `arviz`'s count would bias it down by $1 / (2n)$ .
- **Control: `kde_quantile`**. The plain alpha-quantile of the same Gaussian KDE as `hdi_kde` (same bandwidth rule, same window), with its KDE ES and no `level`. It differs from `hdi_kde` only in the last step, so comparing the two isolates what the highest-density construction adds beyond the smoothing. Not an HDI method (`is_hdi` is false).

## Outputs
- Forecasts: `reports/forecasts/<symbol>/<method>.parquet`
- Backtest tables: `reports/backtest/*.csv`
- Figures: `reports/figures/` (generated by `tailrisk.plots`; never hand-made)
- Report: `reports/report.md`, `reports/report.tex`, `reports/report.pdf` (built by `python -m tailrisk.report`)
- Method explainers: `docs/methods/<topic>.md`

## Working rules
- Run tests with `.venv\Scripts\python -m pytest`. Each agent edits only the files it owns. Do not commit;
  the coordinator reviews and commits.

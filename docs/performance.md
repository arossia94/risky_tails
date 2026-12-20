# Performance log

This documents every change made to the code to improve its speed. It measures and records the improvement, as well as shows the tests performed to check that the behavior did not change.
 The proof is `tests/test_golden.py`, which recomputes the golden forecasts in `tests/golden/` and requires them to match
bit for bit. Each entry says what changed, the timing before and after, and the mechanism that makes
it faster. Anything that would change the numbers is listed under *Proposals* instead.

## Setup

**Machine.** Intel Core i7-8750H (6 cores / 12 threads, 2.2 GHz base, AVX2, no AVX-512), 16 GB RAM,
Windows 11 (build 26300), on mains power. Python 3.12.10, numpy 2.5.5 (scipy-openblas 0.3.34),
scipy 1.18.1, pandas 3.1.1, torch 2.15.0+cpu.

**Golden configuration** (`benchmarks/make_golden.py`, recorded in `tests/golden/manifest.json`):

| | |
|---|---|
| symbols | QQQ (shortest series: 6964 returns from 1999-03), KO (full length: 11814 returns from 1980), PG (heaviest tails: excess kurtosis 64) |
| alphas, window, seed | `config.ALPHAS`, `config.WINDOW` = 1000, `config.SEED`; each model's default refit schedule |
| deterministic methods | full period, `config.START` to `config.END` (5964 / 10814 / 10814 forecasts) |
| `qcnn`, `qcnn_w1000` | **reduced**: the first 2751 returns of each symbol (1751 forecasts, 8 refits at t = 1000, 1250, ..., 2750) |

The reduced CNN configuration is used because a full-period `qcnn` run takes about 7.6 minutes per
symbol (KO, measured by the coordinator before this work; 2.9 minutes for `qcnn_w1000`), which is too
slow to repeat for every change. With 2751 returns, `qcnn` trains on 1000, 1250, ..., 2500 returns and then on
2500 rolling ones, so both the growing and the rolling phase are covered. `qcnn_w1000` always trains
on 1000, so the two variants differ from the second refit on. Both variants are in the golden set:
they share the class but not the training data, and the 2500-day fits have 15 gradient steps per
epoch against 6, so their timings differ. With only 2751 returns, the short/long distinction between
QQQ and KO does not apply to the CNN rows.

**How to reproduce.**

```powershell
.venv\Scripts\python benchmarks/make_golden.py              # golden files (only before optimizing)
.venv\Scripts\python -m pytest tests/test_golden.py         # golden check, CNN on a KO prefix
$env:TAILRISK_GOLDEN_FULL = "1"; .venv\Scripts\python -m pytest tests/test_golden.py   # full CNN check (~6 min)
.venv\Scripts\python benchmarks/bench.py --repeat 5          # timings, split fit/predict/engine
.venv\Scripts\python benchmarks/bench.py --methods student_t --symbols KO --profile 25
.venv\Scripts\python benchmarks/ab_baseline.py --rev ae9bfdf # interleaved A/B: baseline vs working tree
.venv\Scripts\python benchmarks/bench_parallel.py --n-jobs 1 6   # run_many serial vs worker processes
```

The default golden test adds about a minute to the test suite, mostly the full-period `student_t`
runs.

`bench.py` reports the median wall time of `engine.forecast` over the repeats, and splits it into
time inside the model's `fit`, `predict` and `forecast_windows` (method compute) and the remainder
(engine overhead: slicing, rng creation, filling the output arrays, building the frame). The baseline
and entries 1-6 were timed with no other heavy program running (a browser and sync clients were
open). The machine got busier later in the session; entry 7 and the summary say where that matters.

## Baseline (commit `ae9bfdf`)

Median of 5 runs (CNNs: 3), seconds per symbol, golden configuration. "fwin" is the time used by the method `forecast_windows`; "engine" is everything outside the model's methods.

| Method | Symbol | Number of forecasts | Total time [s] | fit [s] | predict [s] | fwin [s] | engine [s] |
|---|---|---:|---:|---:|---:|---:|---:|
| historical | QQQ / KO / PG | 5964 / 10814 / 10814 | 0.222 / 0.413 / 0.410 | | | 0.220 / 0.410 / 0.407 | 0.002 |
| gaussian | QQQ / KO / PG | 5964 / 10814 / 10814 | 0.025 / 0.046 / 0.044 | | | 0.023 / 0.044 / 0.042 | 0.002 |
| student_t | QQQ | 5964 | 9.346 | 4.258 | 4.976 | | 0.112 |
| student_t | KO | 10814 | 16.604 | 7.384 | 9.019 | | 0.201 |
| student_t | PG | 10814 | 16.995 | 7.739 | 9.083 | | 0.206 |
| hdi_empirical | QQQ / KO / PG | 5964 / 10814 / 10814 | 0.190 / 0.360 / 0.364 | | | 0.188 / 0.358 / 0.362 | 0.002 |
| hdi_kde | QQQ / KO / PG | 5964 / 10814 / 10814 | 4.505 / 8.421 / 8.243 | | | 4.502 / 8.419 / 8.240 | 0.002 |
| qcnn | QQQ | 1751 | 83.931 | 82.702 | 1.237 | | 0.013 |
| qcnn | KO | 1751 | 50.154 | 48.949 | 1.199 | | 0.012 |
| qcnn | PG | 1751 | 43.572 | 42.328 | 1.231 | | 0.013 |
| qcnn_w1000 | QQQ | 1751 | 53.528 | 52.316 | 1.211 | | 0.012 |
| qcnn_w1000 | KO | 1751 | 25.104 | 23.838 | 1.214 | | 0.012 |
| qcnn_w1000 | PG | 1751 | 20.977 | 19.781 | 1.201 | | 0.012 |

The CNN rows cover 1751 forecasts (8 refits), not the full period. Every symbol has the same training
lengths there, so the same cost per epoch; QQQ is slowest because its fits run more epochs before
early stopping (inferred from that, not counted per fit).

**Where the time goes** (cProfile, `torch.profiler` and stage timers; scripts in `benchmarks/`):

- **Engine overhead is negligible** everywhere: 2 ms per symbol on the fast path (building the
  frame), 0.2 s (1.2%) for the `student_t` loop, 12 ms for the CNNs. Nothing in `engine/core.py`
  is worth optimizing for a single forecast; the only engine-level gain is running symbols in
  parallel (entry 7).
- **historical, gaussian, hdi_empirical** take under 0.5 s per symbol (one `np.sort` of all windows
  plus a few reductions). Not worth touching.
- **student_t**: `predict` costs more than the fits. Each day calls `scipy.stats.t.ppf` and
  `t.pdf` once per alpha, six calls through scipy's generic `rv_continuous` layer (argument checks,
  broadcasting, `apply_where`), about 140 us each, for three numbers. The fits (2163 L-BFGS-B
  runs on KO, 14 likelihood evaluations each) cost 3.4 ms each, of which the likelihood itself is
  only about 0.9 ms (14 x 67 us); the rest is scipy's Python layer around the Fortran L-BFGS-B.
- **hdi_kde** (stage timers on 2560 KO windows): `_mass_curve` (stable argsort of the 4094 cell
  values, four gathers, three cumulative sums) 50%, `kde_grid` (binning, the Gaussian kernel, three
  FFTs of length 4096) 33%, the exact-KDE ES/level (`ndtr` and `exp` over the 1000 points, per
  alpha) 13%. The stable argsort itself is cheap (timsort finds the monotone runs of a density).
  All of it is vectorized, but with the default block of 256 windows every `(256, 4094)` float64
  work array is 8 MB, so a block's dozen arrays overflow the 9 MB L3 cache: the code is
  memory-bound.
- **qcnn, qcnn_w1000**: 97-98% in `fit`. Inside it (torch profiler, 10 epochs of a 2500-day fit):
  oneDNN convolution backward 44%, forward 14%, `Adadelta.step` 9% (a Python loop over 14
  parameter tensors, 12 small ops each), deterministic-mode NaN fill of new tensors 5%, padding
  5%; the rest is autograd and many small ops. `predict` (one 128-step forward pass per day)
  is 0.7 ms per call, 2.5% of the total. The first fit in a process is about 2 s slower (one-time
  set-up, presumably oneDNN kernel generation; not profiled).

## Optimizations

Each entry is one self-contained diff. "Golden" means `tests/test_golden.py` passed bit for bit
(deterministic methods on the full golden configuration; CNN changes also with
`TAILRISK_GOLDEN_FULL=1`), together with the full test suite. Timings are medians of 5 runs (CNN: 3)
in seconds; the ranges of before and after do not overlap unless said.

### 1. `student_t`: one scipy call per day for all alphas (`methods/parametric.py`)

**Change.** `StudentT.predict` calls `stats.t.ppf(alphas, nu)` once and `stats.t.pdf(t_a, nu)` once,
instead of both once per alpha. The VaR/ES arithmetic still runs per alpha on `np.float64` scalars.

| symbol | before | after | speedup | predict before -> after |
|---|---:|---:|---:|---:|
| QQQ | 9.346 | 6.177 | 1.51x | 4.976 -> 1.856 |
| KO | 16.604 | 10.917 | 1.52x | 9.019 -> 3.358 |
| PG | 16.995 | 11.052 | 1.54x | 9.083 -> 3.346 |

**Why it is faster.** The cost of a `scipy.stats` call on three numbers is the call itself
(argument validation, broadcasting, the `apply_where` dispatch), not the math. Six calls per day
became two: 2.7x less time in `predict`.

**Why the bits do not change.** `ppf` and `pdf` are elementwise, so each element is computed as
before (checked on 20,000 random parameter sets: all equal). The formulas are kept on scalars on
purpose: computing them on arrays gave 1-ulp differences in ES in 4 of 60,000 values, because
`np.float64 ** 2` goes through the C `pow` while an array `** 2` is a multiplication, and MSVC's
`pow(x, 2)` is not always correctly rounded. Golden: passed.


### 2. `hdi_kde`: blocks of 16 windows instead of 256 (`methods/hdi.py`)

**Change.** Default `KDEHDI(batch=16)` (was 256). `batch` only splits the windows into blocks; every
operation acts row by row, so results do not depend on it (already asserted by
`test_kde_batch_size_does_not_change_results`).

| symbol | before | after | speedup |
|---|---:|---:|---:|
| QQQ | 4.505 | 2.938 | 1.53x |
| KO | 8.421 | 5.415 | 1.56x |
| PG | 8.243 | 5.403 | 1.53x |

**Why it is faster: cache locality.** A block creates about a dozen `(batch, 4094)` float64 work
arrays (grid densities, cell values, sort order, cumulative sums). At 256 windows each is 8 MB and
together they overflow the 9 MB L3 cache, so every pass streams from DRAM; at 16 each is 0.5 MB and
a block stays in cache. Below 16 the per-block Python and numpy call overhead takes over (KO, one
run each: 256: 8.29 s, 128: 7.46, 64: 7.15, 32: 6.27, 16: 5.42, 8: 5.95). The best value depends on
the cache size; 16 to 32 should suit any recent CPU. Golden: passed.

### 3. `hdi_kde`: evaluate the even kernel once per offset (`methods/hdi.py`, `kde_grid`)

**Change.** The sampled Gaussian kernel on the circular FFT offsets `-(g-1),...,-1,0,1,...,g` is computed
on `0..g` and mirrored, instead of evaluating `exp` on all `2g` offsets.

| symbol | before | after | speedup |
|---|---:|---:|---:|
| QQQ | 2.938 | 2.785 | 1.05x |
| KO | 5.415 | 5.053 | 1.07x |
| PG | 5.403 | 5.022 | 1.08x |

**Why it is faster.** Half the `exp` evaluations (2049 instead of 4096 per window). **Why the bits
do not change:** the old `z` for offset `-k` is `(-k) * r = -(k * r)` exactly (negation is exact in
floating point), so `z * z` and the kernel value are the same numbers. Golden: passed.

### 4. `hdi_kde`: flat gather in `_mass_curve` (`methods/hdi.py`)

**Change.** The four `np.take_along_axis(a, order, axis=1)` calls that sort the cell values and
their mass increments become `a.ravel()[flat]` with one precomputed `flat = order + width * row`.

| symbol | before | after | speedup |
|---|---:|---:|---:|
| QQQ | 2.785 | 2.602 | 1.07x |
| KO | 5.053 | 4.617 | 1.09x |
| PG | 5.022 | 4.612 | 1.09x |

**Why it is faster.** `take_along_axis` builds a broadcast 2-D fancy index (a row-index array and
the order) on every call and goes through numpy's multi-index path; a 1-D index into the flattened
array is a plain gather, and the index is built once for the four arrays (7.2 ms against 4.1 ms per
gather on a 256 x 4094 block). The same elements are picked, so the bits cannot change. Golden:
passed.

### 5. `hdi_kde`: `scipy.fft` instead of `numpy.fft` (`methods/hdi.py`, `kde_grid`)

**Change.** The three FFTs of the convolution use `scipy.fft.rfft`/`irfft`.

| symbol | before | after | speedup |
|---|---:|---:|---:|
| QQQ | 2.602 | 2.419 | 1.08x |
| KO | 4.617 | 4.437 | 1.04x |
| PG | 4.612 | 4.393 | 1.05x |

The KO ranges overlapped, so it was re-timed as an interleaved A/B (7 runs each, same process,
swapping the module): numpy 4.625 s (4.531-4.816), scipy 4.367 s (4.313-4.470), 1.06x, with the
slowest scipy run faster than the fastest numpy run.

**Why it is faster.** Both libraries use the same pocketfft algorithm, but `scipy.fft` transforms
several rows of a 2-D array together, one per SIMD lane, while `numpy.fft` applies the 1-D plan row by
row (0.78 against 1.11 ms for the three transforms of a 16-row block). Each lane does the scalar
arithmetic of a single transform, which is why the output is bit-identical (checked on random and
real blocks, and by the golden test). Caveat: this ties the KDE bits to scipy's FFT rather than
numpy's; an upgrade of either library can move them at the 1e-16 level, which the golden test
would flag. Golden: passed.

### 6. CNNs: multi-tensor ("foreach") Adadelta (`methods/qcnn.py`)

**Change.** `torch.optim.Adadelta(..., foreach=True)`. On CPU torch defaults to the single-tensor
implementation; on CUDA foreach is already its default, so GPU runs are unaffected.

| method | symbol | before | after | speedup |
|---|---|---:|---:|---:|
| qcnn | QQQ | 83.931 | 78.727 | 1.07x |
| qcnn | KO | 50.154 | 48.113 | 1.04x |
| qcnn | PG | 43.572 | 42.040 | 1.04x |
| qcnn_w1000 | QQQ | 53.528 | 51.715 | 1.04x |
| qcnn_w1000 | KO | 25.104 | 23.845 | 1.05x |
| qcnn_w1000 | PG | 20.977 | 20.272 | 1.03x |

**Why it is faster: interpreter overhead.** The default optimizer step loops in Python over the 14
parameter tensors (7 convolutions, weight and bias) and issues 12 small ops per tensor (step count,
`mul_`, `addcmul_`, `add`, `sqrt_`, `add`, `sqrt_`, `div_`, `mul_`, `mul_`, `addcmul_`, `add_`),
each a Python-to-ATen dispatch on a tensor of at most a few hundred elements: about 170 dispatches
per step. The foreach step issues each op once for the whole list and loops in C++. The arithmetic
is the same op sequence per tensor, and torch's CPU
foreach kernels apply the same per-tensor kernels, so the weights are bit-identical: checked on a
1000-day fit (state dict, epochs run and 250 forecasts) and by the full golden run (48 fits).
The gain is small because the step was 9% of a fit; convolution forward and backward, which this
does not touch, are about 60%. Golden: passed.

**Size of the gain, measured three ways.** (a) The step alone, on the real network with one thread,
in 20 interleaved blocks of 500 steps: 1149 us per step by default, 618 us with foreach, a saving of
0.53 ms per step. (b) A 1000-day fit (65 epochs of 6 steps, about 390 steps, so 0.21 s predicted):
5.76 s (5.70-6.05) to 5.56 s (5.49-5.65) over 5 fits each, with a reference rerun afterwards at
5.72 s to rule out drift; the measured saving, 0.20 s, matches the prediction. (c) The golden runs
in the table above, all six faster with non-overlapping ranges. A 2500-day fit has 15 steps per
epoch, so `qcnn` gains more per fit than `qcnn_w1000`. In the later interleaved A/B on a loaded
machine (summary table) `qcnn_w1000` on KO showed no measurable difference: the expected saving,
about 1.7 s per run, is smaller than that run's noise (baseline range 30.1-34.5 s).

### 7. Engine: `run_many(..., n_jobs=N)` runs (symbol, model) tasks in worker processes (`engine/core.py`)

**Change.** New keyword `n_jobs` (default 1: the old serial loop, unchanged). With `n_jobs > 1` the
(symbol, model) forecasts are submitted to a `ProcessPoolExecutor`; results are collected and files
written by the calling process in the serial order. New test
`test_run_many_in_worker_processes_matches_golden` (fast methods by default, every golden method with
`TAILRISK_GOLDEN_FULL=1`) and `benchmarks/bench_parallel.py`.

**Why the results cannot change.** A forecast is a pure function of (model, series, cfg, symbol):
the random streams come from (seed, symbol, refit index), the CNN pins torch to one thread inside
`fit`/`predict`, and no method keeps state between calls. A worker computes exactly what the serial
loop would. What is being parallelized is each pair `(symbol,method)`, thus what it's executed to obtain each individual result is still being computed serially. Checked: every golden file reproduced bit for bit from 6 workers (all 7 methods).

**Timings** (golden configuration, one run each, serial then parallel in the same 11 minutes):

| group | tasks | serial | 6 workers | speedup |
|---|---:|---:|---:|---:|
| historical, gaussian, student_t, hdi_empirical, hdi_kde (full period) | 15 | 45.97 | 42.07 | 1.09x |
| qcnn, qcnn_w1000 (reduced configuration) | 6 | 408.00 | 187.39 | 2.18x |
| total | 21 | 453.96 | 229.45 | 1.98x |

**Why it is faster, and why only about 2x on 6 cores.** The tasks are independent and the CNN is
pinned to one thread, so 6 processes do 6 fits at once. But this laptop cannot run 6 cores at
single-core speed. The same fixed-work CNN fit (30 epochs, 1000 days, one thread) took 3.00 s alone,
6.0-6.2 s each with 3 copies running, and 8.8-9.0 s each with 6 copies. Windows' processor
performance counter fell from about 173% of the 2.2 GHz base clock with one copy to 70-100% with
six: power and thermal limits cut the clock, and the copies share the L3 cache and memory bandwidth. Throughput with 6
workers is therefore 6 / 8.9 = 0.67 fits per second against 1 / 3.0 = 0.33: 2.0x, which matches
the CNN group. A desktop CPU without these limits should get closer to 6x (not measured).

**Overhead.** Starting the pool costs about 2.2 s (spawning processes and importing numpy, pandas
and scipy; 3 Gaussian tasks took 0.15 s serially, 2.32 s in the pool). Torch models add the torch
import and the first-fit warm-up in every worker: 3 one-fit CNN tasks took 13.3 s serially and
14.2 s in the pool. It pays off only for long tasks, and a group finishes no sooner than its
longest task, slowed by the shared load: that is why the deterministic group, dominated by three
`student_t` tasks, gains almost nothing.

**Use in `tailrisk.run`.** At the time of this entry `run.run` called `run_many` once per (symbol, method)
to time each, so it always ran serially. Since commit `d7cc63d`, `python -m tailrisk.run --n-jobs N`
computes the forecasts in worker processes. Estimated full-universe `qcnn` run on this laptop: about
2.5 h serial (20 symbols at up to ~7.6 min) against roughly half that with 6 workers, given the 2x
throughput limit measured above (estimate, not measured).

**Machine-state caveat.** During these runs the machine was slower than an hour earlier (other
programs were using 18-24% of the CPU, and a single `qcnn_w1000` benchmark run took 41% longer than
at 17:15). Serial and parallel were measured back to back, so the ratio holds, but the absolute
numbers in this table are not comparable with entries 1-6. For that reason the summary below
cross-checks entries 1-6 with an interleaved A/B measurement.

## Tried or considered, not applied

- **Deterministic-mode NaN fill off during CNN fits.** With `torch.use_deterministic_algorithms(True)`,
  torch fills every new tensor with NaN (about 16 us per 128 x 8 x 128 tensor, 5% of a fit).
  Turning it off (`torch.utils.deterministic.fill_uninitialized_memory = False` inside `fit`) was
  bit-identical on a 1000-day fit and 4% faster (5.51 against 5.76 s; with foreach as well, 5.29 s).
  Not applied: the fill is the safety net that makes a kernel reading uninitialized memory fail
  visibly instead of varying silently, and the flag is process-global. Listed as a proposal.
- **`special.stdtrit(nu, alphas)` instead of `stats.t.ppf`** in `StudentT.predict`: bit-identical
  in scipy 1.18 (it is what `t.ppf` calls) and about 0.6 s per symbol faster. Skipped: it relies on
  scipy's internal dispatch to stay bit-equal, and `stats.t.ppf` reads better.
- **Faster Student-t likelihood** (`_nll`: reuse `x - mu`, fewer `np.mean` wrappers): the likelihood
  is about 0.9 ms of a 3.4 ms fit; the rest is scipy's Python wrapper around L-BFGS-B. At most about
  8% of fit time. Skipped as not worth the churn. Bypassing `optimize.minimize` would need private
  scipy APIs.
- **historical, gaussian, hdi_empirical**: under 0.5 s per symbol, nothing worth changing. An
  incremental sorted window (O(n) per day instead of a sort) would be slower in Python than numpy's
  vectorized sort of all windows.
- **hdi_kde, the rest**: after entries 2-5 the remaining cost is spread over `_mass_curve`'s
  elementwise preparation, the FFTs, and the exact-KDE tail sums (`ndtr` over all points, which
  cannot be truncated without changing the sums). Further gains would need fusing those passes
  into one loop per window (Numba, see proposals).
- **CNN validation and prediction on the receptive field only** (64 inputs instead of 128). The
  last output depends only on the last 64 inputs, so this is mathematically identical, but one DNN
  may pick a different kernel for a different shape, so it is not guaranteed bit-identical. The
  gain is small (validation is roughly 6% of a fit, estimated from the profile's call counts and
  sizes; `predict` is 2.5%; halving the input would save at most about half of each, so about 4% in
  total). Not tried. The speed matters mostly for the backtest, which packs decades of refits and
  daily forecasts into one run. In live use there would be one fit of several seconds about once a
  year per symbol (refits are every 250 days), plus 0.7 ms per day, so a 4% gain would be irrelevant. That is true of most of
  the speedups in this log, not just this one.
- **Thread-level parallelism inside `KDEHDI.forecast_windows`** (blocks in a thread pool; numpy
  releases the GIL). Would be bit-identical, but it duplicates what entry 7 does across symbols,
  adds code to a method, and fights the same power limits. Not tried.
- **Engine: predict once per refit block when `predict` ignores `recent`.** For example, a class
  attribute `predict_uses_recent = False` in `engine/base.py`, and the engine repeats the row for the
  block. Identical output by construction. `student_t` would make 2163 `predict` calls on KO instead of
  10814 since it refits every 5 days and that fit is used to predict the next five. Estimated running time gain from 3.4 to 0.7 s, total about 11 to 8 s. Not applied: with the default settings only
  `student_t` would gain (the other classical and HDI methods refit daily, and the CNN's input changes
  every day), and it would save under a minute over the 20 symbols. In return, the shared
  interface would get an extra flag, and a method that set it wrongly would silently repeat stale
  forecasts.

## Proposals (need approval; not applied)

**Numerics-preserving, but a policy choice (author):**

1. **NaN fill off during CNN fits** (above): bit-identical, 4% faster, at the cost of torch's
   uninitialized-memory safety net.

**Modelling changes (would change the golden results; not optimizations):**

2. CNN: mixed precision or bfloat16, a larger batch, a different optimizer or learning-rate schedule,
   GPU training as the reference, or `torch.compile` (fused kernels change float32 rounding).
3. CNN: warm-starting each refit from the previous network (fewer epochs). This would also make a
   fit depend on the previous one. And it'd impact only the every-250-days refit.
4. Student-t: warm-starting L-BFGS-B from the previous fit (fewer iterations). The spec requires
   that a fit never depends on an earlier one.
5. KDE: a coarser grid (`grid_size` 1024), a different bandwidth or an analytic FFT of the kernel.

**New dependency (approval needed):**

6. **Numba** for `hdi_kde`'s per-window passes (`_mass_curve` and the tail sums) and the
   Student-t likelihood. Fusing the half-dozen array passes into one loop per window would cut the
   memory traffic that dominates now. The gain is not measured. Bit-identity is not automatic:
   numpy's pairwise summation and cumsum order would have to be reproduced exactly, or the golden
   tolerance relaxed with an explanation.

## Summary

**Per method, one process** (golden configuration, seconds, summed over QQQ + KO + PG, with KO in
brackets; medians measured step by step in the quiet first half of the session, 16:30 to 17:30;
methods whose code did not change keep their baseline figure):

| method | baseline | final | speedup | entries |
|---|---:|---:|---:|---|
| historical | 1.045 (0.413) | unchanged | 1.00x | none |
| gaussian | 0.115 (0.046) | unchanged | 1.00x | none |
| student_t | 42.945 (16.604) | 28.146 (10.917) | **1.53x** (1.52x) | 1 |
| hdi_empirical | 0.914 (0.360) | unchanged | 1.00x | none |
| hdi_kde | 21.169 (8.421) | 11.249 (4.437) | **1.88x** (1.90x) | 2, 3, 4, 5 |
| qcnn (reduced config) | 177.657 (50.154) | 168.880 (48.113) | 1.05x (1.04x) | 6 |
| qcnn_w1000 (reduced config) | 99.609 (25.104) | 95.832 (23.845) | 1.04x (1.05x) | 6 |
| all, serial | 343.45 | 306.18 | 1.12x | |

**Cross-check, interleaved A/B** (`benchmarks/ab_baseline.py`, baseline modules from `ae9bfdf`
against the final working tree, alternating run by run, at 18:00 to 18:20 on a loaded machine, so
absolute times are 20-40% higher than above; outputs bit-identical in every row):

| method | QQQ | KO | PG |
|---|---:|---:|---:|
| historical (control, code unchanged) | 1.04x | 0.91x | 0.99x |
| student_t | 1.62x | 1.59x | 1.42x |
| hdi_kde | 1.56x | 1.74x | 1.70x |
| qcnn | | 1.07x | |
| qcnn_w1000 | | 1.00x | |

The control shows the noise level, about +-10% on sub-second runs. The speedups agree with the
step-by-step figures, a little lower for `hdi_kde`, whose cache gain (entry 2) shrinks when other
programs share the L3 cache. For `qcnn_w1000` the foreach saving (about 1.7 s per run) is below
that run's noise; see entry 6 for the direct measurements.

**Across symbols** (entry 7): the whole golden configuration through `run_many` took 453.96 s serially
and 229.45 s with 6 worker processes (1.98x; CNN group 2.18x), measured back to back. On this
laptop, about 2x is the ceiling for 6 processes because of the clock drop under all-core load.

**Full-period estimates** (not measured): the deterministic rows above are already full-period.
For the CNNs, a 4-5% gain on the reduced configuration means `qcnn` on KO goes from about 7.6 to
7.3 minutes. A full-universe CNN run would take roughly half the time with `n_jobs=6`, which `run.py`
passes through since commit `d7cc63d` (entry 7).

**Golden status.** After every entry: `tests/test_golden.py` bit-identical (deterministic methods on
the full golden configuration; after entry 6 also `TAILRISK_GOLDEN_FULL=1`, all 48 CNN fits) and the
whole suite green. Final state: 157 passed in the default mode; 161 passed with
`TAILRISK_GOLDEN_FULL=1` (12 min 23 s), which adds the full CNN golden runs and the worker-process
test on all 7 methods.
# Quantile CNN (QCNN) for VaR

Written for a reader who knows probability but is new to risk management and to neural networks used
as quantile estimators. Code: `src/tailrisk/methods/qcnn.py` (`QuantileCNN`); tests: `tests/test_qcnn.py`.

Source: G. Petneházi, *Quantile Convolutional Neural Networks for Value at Risk Forecasting*,
[arXiv:1908.07978](https://arxiv.org/abs/1908.07978) (v4, 2020). The paper has a single author. The project
notes cite it as "Chen et al.", which is a mis-attribution.

## 1. The idea in one paragraph

The classical estimators (historical, Gaussian, Student-t) treat the last 1000 returns as an i.i.d. sample
and read off a quantile. They ignore the *order* of the returns, so they cannot react to "the last two
weeks were violent". A conditional quantile model instead estimates `q_alpha(r_t | r_{t-1}, r_{t-2}, ...)`,
a function of the recent path. The QCNN learns that function with a small convolutional network. It is
trained directly on the quantity we want, a quantile, through the pinball loss. The network outputs
quantiles, not a mean and variance plugged into an assumed distribution.

## 2. Quantile regression and the pinball loss

For a level `tau` in (0, 1) and residual `u = y - q`, the pinball (check) loss is

```
rho_tau(u) = tau * u          if u >= 0
           = (tau - 1) * u    if u <  0
```

It is the paper's eq. (1), summed over observations. It is an asymmetric absolute value. Under-predicting
`y` costs `tau` per unit, and over-predicting costs `1 - tau` per unit.

**Why its minimizer is the tau-quantile.** Let `Y` have CDF `F` and consider the constant forecast `q`. Then

```
L(q) = E[rho_tau(Y - q)] = tau * E[(Y - q) 1{Y >= q}] + (tau - 1) * E[(Y - q) 1{Y < q}].
```

Differentiate under the expectation. Moving `q` up by `dq` lowers the first term by `tau * P(Y >= q) dq`
and raises the second by `(1 - tau) * P(Y < q) dq`, so

```
L'(q) = -tau * (1 - F(q)) + (1 - tau) * F(q) = F(q) - tau.
```

`L` is convex, and `L'(q) = 0` exactly when `F(q) = tau`. The minimizer is the tau-quantile. The argument
works conditionally as well. If `q(x)` ranges over a rich enough function class, minimizing
`E[rho_tau(Y - q(X))]` gives `q(x) = F^{-1}_{Y|X=x}(tau)` for each `x`. That is quantile regression
(Koenker). Replacing the linear `q(x)` with a neural network gives *deep* quantile regression. The same
argument underlies the pinball-loss score in our backtest: it is a strictly consistent scoring function
for quantiles, so the true quantile has the lowest expected score.

Two practical remarks:

- The loss is not differentiable at `u = 0`, but subgradients work fine with SGD-type optimizers.
- At `tau = 0.01` only 1% of the observations sit below the target quantile, so the gradient signal
  that pins down the tail comes from about 10 observations per 1000 days. See section 6.

`VaR_alpha = -q_alpha` (the project sign convention), so a network trained at `tau = alpha` produces VaR
directly.

## 3. Architecture

The architecture follows the paper's Sec. 3.3 (a WaveNet-style network):

| layer | what it does |
|---|---|
| input | `L = 128` standardized log returns `z_{t-127}, ..., z_t`, one channel |
| 6 x causal dilated Conv1d | 8 filters, kernel size 2, dilation 1, 2, 4, 8, 16, 32, ReLU |
| 1x1 Conv1d (linear) | one output channel per alpha (here 3) |
| monotone head | `q_1 = c_1`, `q_k = q_{k-1} + softplus(c_k)` |

- **Causal** means the output at position t sees only inputs at positions `<= t`. It is implemented by
  padding on the left only.
- **Dilated** means layer l skips `2^(l-1) - 1` points between its two taps. The receptive field grows
  exponentially: `1 + sum(dilations) = 64` days. The forecast for tomorrow depends on the last 64
  returns. The other 64 positions of the 128-long input matter only during training (see below).
- **Sequence to sequence.** The network outputs a value at each of the 128 positions. The target at
  position t is the next return `z_{t+1}` ("the output sequences are the inputs shifted by 1 step"). One
  training sequence therefore holds 128 forecasting problems. For prediction only the last position is
  used: it is the forecast for the day after the input ends.
- **Size.** 6 conv layers with `1*8*2 + 5*(8*8*2)` weights plus biases, and the head: 731 parameters in
  total. It is a very small network.

### One network for all alphas, and quantile crossing

The paper trains one single-output network per quantile level. Here one network outputs all levels. The
1x1 head emits `c_1, c_2, c_3`, and the quantiles (alphas sorted ascending) are

```
q_{alpha_1} = c_1,   q_{alpha_k} = q_{alpha_{k-1}} + softplus(c_k)  (k >= 2)
```

Because `softplus > 0`, `q_{0.01} <= q_{0.025} <= q_{0.05}` holds for every input. It holds exactly, not
on average. Separately trained networks can *cross*: a 1% quantile above the 5% quantile, which is a
logically impossible forecast. They often do on inputs unlike the training data. The loss is the mean of
the pinball losses of all levels. Sharing the convolutional trunk also lets the rarer 1% level borrow
feature learning from the 5% level.

In float32, softplus of a very negative number underflows to exactly 0. For inputs hundreds of standard
deviations outside the training range two quantiles can then coincide. They still never cross, because
float rounding is monotone. The test suite checks both properties.

## 4. Training protocol (as run in this project)

Each refit (every 250 trading days by default) receives the 1000 returns before the refit date and
nothing else:

1. **Inner split.** The first 80% (800 days) is used for gradient steps. The last 20% (200 days) is a
   chronological validation block used only for early stopping.
2. **Standardization.** The mean and standard deviation of the 800 training days are stored in `params`.
   Both inputs and targets are standardized, and forecasts are mapped back with `q = mu + sd * q_z`.
3. **Training sequences.** These are all overlapping 129-day windows inside the 800 days (stride 1, 672
   sequences). The first 128 days are the input, and the same 128 days shifted by one are the target.
4. **Optimization.** Adadelta (lr 1.0, rho 0.95, eps 1e-7), mini-batches of 128 sequences, shuffled
   every epoch, at most 128 epochs. The pinball loss is averaged over positions and alphas.
5. **Early stopping.** After every epoch, the validation loss is the pinball loss of the *last-position*
   forecast for each validation day, exactly as the forecast is used. If it has not improved for 16
   epochs, training stops and the best weights are restored. The validation targets never enter a
   gradient. Their inputs (the 128 days before each) may overlap the training block, which is legitimate
   because those are past data.
6. **Initialization.** Glorot-uniform kernels and zero biases (the Keras defaults the paper would have
   used). One exception: the head bias starts at the empirical alpha-quantiles of the standardized
   training data, so training starts from historical simulation and learns the conditional correction.
7. **Prediction.** For each day until the next refit, `predict` runs one forward pass on the last 128
   returns and returns `-q` for each alpha.

**Determinism.** Weight initialization and shuffling draw from a `torch.Generator` seeded with
`rng.integers(2**63)` from the engine's per-(symbol, refit) stream. `torch.use_deterministic_algorithms(True)`
is set. torch runs on one CPU thread inside `fit` and `predict`, and the previous setting is restored
afterwards. The thread pinning matters: on CPU, float32 convolution sums are reduced in a
thread-count-dependent order. With 6 threads and with 1 thread, the forecasts differed at the 1e-5
relative level. With one thread, forecasts are bit-identical run to run and across core counts. One
thread was also about 2x faster than six for this tiny network.

**GPU.** `device="cuda"` (or `"auto"`) trains on an NVIDIA GPU. The trained network is moved back to CPU
for `predict`, because single-sample forward passes are faster on CPU than through GPU kernel launches. On
the development machine (GTX 1060 Max-Q, Pascal sm_61) training was about 5x faster per epoch than on CPU.
GPU runs were bit-identical run to run on that GPU, but they differ from CPU runs at about 1e-4 relative.
The golden outputs must therefore be produced on CPU. Note that the PyPI torch wheel for Windows is
CPU-only. GPU use needs the CUDA build (`--index-url https://download.pytorch.org/whl/cu126`; the cu128+
builds have dropped Pascal GPUs).

## 5. Deviations from the paper

The paper is 5 pages long and leaves many details unspecified. Every choice below either departs from
the text or fills a gap.

1. **Single-asset training only (departure).** The paper's headline result is the *joint* QCNN, trained
   on 100 stocks at once. The engine contract gives a method only the history of the symbol being
   forecast, so we implement the paper's *single-stock* QCNN. That is the variant the paper reports as
   badly under-covering (5% VaR exceeded 12.7% of the time, 1% VaR 6.0%).
2. **Rolling refits on a 1000-day window (departure).** The paper fits once on the first 70% of each
   series (about 1760 days) and forecasts the last 30% without refitting. Here the engine refits every
   250 days on the trailing 1000 days, so each network sees fewer data than in the paper.
3. **Early stopping on a chronological 20% validation block (departure).** The paper trains for a fixed
   128 epochs with no validation. Here 128 is the maximum, with patience 16, and the best weights are
   restored. Gradient steps use only 800 of the 1000 days. `val_frac=0` reproduces the paper's fixed
   schedule on all 1000 days.
4. **One multi-quantile network with a monotone head (departure).** The paper uses one single-output
   network per quantile level, without any crossing control. Here one network has a softplus-increment
   head (section 3), and the loss is the mean pinball loss over levels.
5. **Quantile levels (departure).** The paper uses 5%, 1% and 0.1%. Here the levels are 1%, 2.5% and 5%
   (project config).
6. **Head bias initialized at the empirical quantiles (filled gap / departure).** The paper does not
   describe initialization. The Keras default would have been zero biases. `init_quantile_bias=False`
   restores that.
7. **Adadelta settings (filled gap).** The paper names Adadelta (Zeiler 2012) without settings. We use
   lr 1.0, rho 0.95, eps 1e-7, the Keras 2.2 defaults of 2019. PyTorch's defaults differ (rho 0.9, eps 1e-6).
8. **Initialization scheme (filled gap).** Glorot-uniform kernels and zero biases, assumed from the Keras
   defaults.
9. **Standardization statistics (filled gap).** The paper says "the dataset was scaled by subtracting the
   mean and dividing by the standard deviation". It does not say whether the test period was included or
   whether the statistics were per stock. We use per refit statistics from the inner training block only,
   with sample std (ddof=1).
10. **Sequence stride and loss positions (filled gap).** "Overlapping 128-step sequences" is read as
    stride 1. The loss covers all 128 output positions, including the first 63, whose receptive field
    extends into the zero left-padding. That is what a Keras `padding="causal"` seq2seq model does.
11. **Loss normalization (filled gap).** We use the mean over observations rather than the sum in eq.
    (1). This rescales the gradient, but Adadelta's step is approximately invariant to that scale.
12. **Precision and threads (filled gap).** float32 (as Keras), with one CPU thread for reproducibility.
13. **Evaluation (departure, project-wide).** The paper scores with the Engle-Manganelli Dynamic Quantile
    test and exceedance rates. This project uses Kupiec, Christoffersen, pinball loss, Diebold-Mariano and
    Fissler-Ziegel (see `docs/methods/backtesting.md`).

ES is not produced (`measures = ("var",)`). The paper does not estimate ES, and a quantile network gives
ES only through extra machinery, such as averaging many quantile levels or a joint VaR-ES loss.

## 6. Known failure modes

- **Data hunger.** About 731 parameters are fit from 800 heavily overlapping sequences, and only about 8
  of the training days fall below the 1% quantile. The 1% forecast is therefore pinned by a handful of
  points. The paper's own single-stock results show severe under-coverage (exceedances 2.5 to 6 times
  the target), and the joint model fixes that by pooling 100 stocks. Expect the single-asset QCNN here to
  be noisy at 1%. Early stopping on 200 validation days is itself noisy: the 1% validation loss is
  driven by about 2 observations. Initializing the head at the empirical quantiles is the main protection,
  because a network that learns little degrades towards historical simulation on 800 days.
- **Non-stationarity.** The network learns "how the recent path maps to the tail" from the last 1000 days
  and freezes it for 250 days. A volatility regime the training window never contained (e.g. 1987,
  2008, March 2020) is extrapolation. Standardization with the training-window `sd` puts inputs from a
  calmer or wilder period on the wrong scale. ReLU networks extrapolate linearly, which can be either too
  timid or too wild. The refit lag means a new regime is learned only at the next refit.
- **Implausible signs.** Nothing forces the 5% quantile to be below zero. An overfitted network can
  forecast a positive quantile, which gives a negative VaR (seen on KO in 2018, section 7).
- **Quantile crossing.** Separately trained quantile networks can produce `VaR_1% < VaR_5%`. The monotone
  head rules this out by construction. The cost is that the 2.5% and 5% levels are tied to the 1% base
  output. Where the base is badly estimated, the others shift with it.
- **Coverage is not guaranteed.** Minimizing pinball loss on finite, overlapping, non-i.i.d. data does
  not guarantee an alpha violation rate out of sample. As with every method here, the backtest reports
  the realized rate. Nothing is assumed.
- **Seed sensitivity.** Different seeds give different networks. Results are reproducible for the
  project seed, but the seed-to-seed spread is part of the method's real uncertainty and is not shown
  by a single run.

## 7. Runtime and a first look

Timing for one symbol over the full period: KO, 1980-01-02 to 2026-11-13, 11,814 returns, 10,814 forecasts
and 44 refits with the default settings. Measured on the development laptop (6-core CPU, GTX 1060 Max-Q):

| training device | wall time per symbol |
|---|---|
| CPU, 1 thread (default) | 3.4 min |
| CUDA (GTX 1060) | 2.3 min |

A refit takes 3 to 13 s on CPU, depending on when early stopping fires. One forward pass takes about
0.8 ms, about 10 s per symbol in total. The GPU speeds up training only. For the 20-symbol universe the CPU
run is about 70 min sequential, and it parallelizes trivially across processes (one thread each).

The GPU caveat is stronger than "differs at 1e-4". On KO, CPU and GPU forecasts differed by more than
0.1% relative on 28% of the days, in 15 of 44 refit blocks. Tiny floating-point differences change which
epoch early stopping picks, and from there the networks diverge. Training a network is a chaotic map
from (data, seed, arithmetic) to weights. Golden outputs must come from CPU.

A first look at KO (CPU), as a sanity check only; the backtest module does the real scoring:

| alpha | violation rate | mean VaR |
|---|---|---|
| 1% | 1.74% | 0.034 |
| 2.5% | 3.91% | 0.024 |
| 5% | 6.75% | 0.019 |

The QCNN under-covers at every level, in the same direction as the paper's single-stock QCNN, but less
severely. On 5 days in early 2018 the 2.5% or 5% VaR is *negative*: the network forecasts a positive
5% quantile, which is economically absurd. This is the data-hunger / extrapolation failure from section 6,
seen in practice. It is left visible rather than clipped. Clipping would be a further undocumented
deviation, and tuning the method on these results would be data snooping.

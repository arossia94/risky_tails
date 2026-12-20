# Quantile CNN (QCNN) for VaR

Written for a reader who knows probability but is new to risk management and to neural networks used
as quantile estimators. Code: `src/tailrisk/methods/qcnn.py` (`QuantileCNN`,
`QuantileCNNW1000`); tests: `tests/test_qcnn.py`.

Source: G. Petneházi, *Quantile Convolutional Neural Networks for Value at Risk Forecasting*,
[arXiv:1908.07978](https://arxiv.org/abs/1908.07978) (v4, 2020). The paper has a single author.

## 1. The idea in one paragraph

The classical estimators (historical, Gaussian, Student-t) treat the last 1000 returns as an i.i.d. sample
and read off a quantile. They ignore the *order* of the returns, so they cannot react to "the last two
weeks were violent". A conditional quantile model instead estimates $q_\alpha(r_t | r_{t-1}, r_{t-2}, ...)$,
a function of the recent path. The QCNN learns that function with a small convolutional network. It is
trained directly on the quantity we want, a quantile, through the pinball loss. The network outputs
quantiles, not a mean and variance plugged into an assumed distribution.

## 2. Quantile regression and the pinball loss

For a level $\tau$ in $(0, 1)$ and residual $u = y - q$, the pinball (check) loss is

$$\rho_\tau(u) = \tau u \quad \text{if } u \ge 0, \qquad \rho_\tau(u) = (\tau - 1) u \quad \text{if } u < 0$$

It is the paper's eq. (1), summed over observations. It is an asymmetric absolute value. Under-predicting
$y$ costs $\tau$ per unit, and over-predicting costs $1 - \tau$ per unit.

**Why its minimizer is the $\tau$-quantile.** Let $Y$ have CDF $F$ and consider the constant forecast $q$. Then

$$L(q) = E[\rho_\tau(Y - q)] = \tau E[(Y - q) 1[Y \ge q]] + (\tau - 1) E[(Y - q) 1[Y < q]].$$

Differentiate under the expectation. Moving $q$ up by $dq$ lowers the first term by $\tau P(Y \ge q) dq$
and raises the second by $(1 - \tau) P(Y < q) dq$, so

$$L'(q) = -\tau (1 - F(q)) + (1 - \tau) F(q) = F(q) - \tau.$$

$L$ is convex, and $L'(q) = 0$ exactly when $F(q) = \tau$. The minimizer is the $\tau$-quantile. The argument
works conditionally as well. If $q(x)$ ranges over a rich enough function class, minimizing
$E[\rho_\tau(Y - q(X))]$ gives $q(x) = F^{-1}_{Y|X=x}(\tau)$ for each $x$. That is quantile regression
(Koenker). Replacing the linear $q(x)$ with a neural network gives *deep* quantile regression. The same
argument underlies the pinball-loss score in our backtest: it is a strictly consistent scoring function
for quantiles, so the true quantile has the lowest expected score.

Two practical remarks:

- The loss is not differentiable at $u = 0$, but subgradients work fine with SGD-type optimizers.
- At $\tau = 0.01$ only 1% of the observations sit below the target quantile, so the gradient signal
  that pins down the tail comes from about 10 observations per 1000 days. See section 6.

$\text{VaR}_ \alpha = -q_\alpha$ (the project sign convention), so a network trained at $\tau = \alpha$ produces VaR
directly.

## 3. Architecture

The architecture follows the paper's Sec. 3.3 (a WaveNet-style network):

| layer | what it does |
|---|---|
| input | $L = 128$ standardized log returns $z_{t-127}, ..., z_t$, one channel |
| 6 x causal dilated Conv1d | 8 filters, kernel size 2, dilation 1, 2, 4, 8, 16, 32, ReLU |
| 1x1 Conv1d (linear) | one output channel per $\alpha$ (here 3) |
| monotone head | $q_1 = c_1$, $q_k = q_{k-1} + \text{softplus}(c_k)$ |

- **Causal** means the output at position $t$ sees only inputs at positions $\le t$. It is implemented by
  padding on the left only.
- **Dilated** means layer $l$ skips $2^{l-1} - 1$ points between its two taps. The receptive field grows
  exponentially: $1 + \sum_{l=1}^{6} 2^{l-1} = 64$ days. The forecast for tomorrow depends on the last 64
  returns. The other 64 positions of the 128-long input matter only during training (see below).
- **Sequence to sequence.** The network outputs a value at each of the 128 positions. The target at
  position $t$ is the next return $z_{t+1}$ ("the output sequences are the inputs shifted by 1 step"). One
  training sequence therefore holds 128 forecasting problems. For prediction only the last position is
  used: it is the forecast for the day after the input ends.
- **Size.** 6 conv layers with $1 \cdot 8 \cdot 2 + 5 \cdot (8 \cdot 8 \cdot 2)$ weights plus biases, and the head: 731 parameters in
  total. It is a very small network.

### One network for all values of $\alpha$, and quantile crossing

The paper trains one single-output network per quantile level. Here one network outputs all levels. The
1x1 head emits $c_1, c_2, c_3$, and the quantiles (values of $\alpha$ sorted ascending) are

$$q_{\alpha_1} = c_1, \qquad q_{\alpha_k} = q_{\alpha_{k-1}} + \text{softplus}(c_k) \quad (k \ge 2)$$

Because $\text{softplus} > 0$, $q_{0.01} \le q_{0.025} \le q_{0.05}$ holds for every input. It holds exactly, not
on average. Separately trained networks can *cross*: a 1% quantile above the 5% quantile, which is a
logically impossible forecast. They often do on inputs unlike the training data. The loss is the mean of
the pinball losses of all levels. Sharing the convolutional trunk also lets the rarer 1% level borrow
feature learning from the 5% level.

In float32, softplus of a very negative number underflows to exactly 0. For inputs hundreds of standard
deviations outside the training range two quantiles can then coincide. They still never cross, because
float rounding is monotone. The test suite checks both properties.

## 4. Training protocol (as run in this project)

There are two variants. They have the same network, settings and seeds. Only the training history differs.

| variant | returns given to each fit |
|---|---|
| `qcnn` (`QuantileCNN`) | 1000 at the first fit, then 1250, 1500, ..., up to 2500; after that the last 2500 |
| `qcnn_w1000` (`QuantileCNNW1000`) | always the last 1000 |

Both start forecasting on the same date as every other method. They refit every 250 trading days, and a
fit sees only returns from before the refit date.

**`qcnn` sees more history than the other methods.** They use 1000 days; it uses up to 2500. If `qcnn`
scores differently, the cause could be the network or the extra data. `qcnn_w1000` is there to separate
the two:

- `qcnn_w1000` against the other methods: same amount of history, different method.
- `qcnn` against `qcnn_w1000`: same method, different history.

Each fit works like this. Numbers are for a 1000-day fit, with the 2500-day fit in brackets:

1. **Inner split.** The first 80%, 800 days [2000], is used for gradient steps. The last 20%, 200 days
   [500], is a chronological validation block used only for early stopping.
2. **Standardization.** The mean and standard deviation of the 800 [2000] training days are stored in
   `params`. Both inputs and targets are standardized, and forecasts are mapped back with
   $q = \mu + \text{sd} \cdot q_z$.
3. **Training sequences.** These are all overlapping 129-day windows inside the training days (stride 1,
   672 [1872] sequences). The first 128 days are the input, and the same 128 days shifted by one are the
   target.
4. **Optimization.** Adadelta (lr 1.0, rho 0.95, eps 1e-7), mini-batches of 128 sequences, shuffled
   every epoch, at most 128 epochs. The pinball loss is averaged over positions and values of $\alpha$. An epoch has
   6 [15] gradient steps, so a longer history also means more steps per epoch.
5. **Early stopping.** After every epoch, the validation loss is the pinball loss of the *last-position*
   forecast for each validation day, exactly as the forecast is used. If it has not improved for 16
   epochs, training stops and the best weights are restored. The validation targets never enter a
   gradient. Their inputs (the 128 days before each) may overlap the training block, which is legitimate
   because those are past data.
6. **Initialization.** Glorot-uniform kernels and zero biases (the Keras defaults the paper would have
   used). One exception: the head bias starts at the empirical $\alpha$-quantiles of the standardized
   training data, so training starts from historical simulation and learns the conditional correction.
7. **Prediction.** For each day until the next refit, `predict` runs one forward pass on the last 128
   returns and returns $-q$ for each $\alpha$.

**Determinism.** Weight initialization and shuffling draw from a `torch.Generator` seeded with
`rng.integers(2**63)` from the engine's per-(symbol, refit) stream. `torch.use_deterministic_algorithms(True)`
is set. torch runs on one CPU thread inside `fit` and `predict`, and the previous setting is restored
afterwards. The thread pinning matters: on CPU, float32 convolution sums are reduced in a
thread-count-dependent order. With 6 threads and with 1 thread, the forecasts differed at the $10^{-5}$
relative level. With one thread, forecasts are bit-identical run to run and across core counts. One
thread was also about 2x faster than six for this tiny network.

**GPU.** `device="cuda"` (or `"auto"`) trains on an NVIDIA GPU. The trained network is moved back to CPU
for `predict`, because single-sample forward passes are faster on CPU than through GPU kernel launches. On
the development machine (GTX 1060 Max-Q, Pascal sm_61) training was about 5x faster per epoch than on CPU.
GPU runs were bit-identical run to run on that GPU, but they differ from CPU runs at about $10^{-4}$ relative.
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
2. **Rolling refits (departure).** The paper fits once on the first 70% of each series (about 1760 days)
   and forecasts the last 30% without refitting. Here the engine refits every 250 days. `qcnn` trains on
   up to 2500 days (2000 for gradient steps, 500 for validation), so a full-length fit has somewhat more
   data than the paper's. Its first fits have less, starting at 1000 days (800 for gradient steps).
   `qcnn_w1000` always trains on 1000 days, so it always has less data than the paper's fit.
3. **Early stopping on a chronological 20% validation block (departure).** The paper trains for a fixed
   128 epochs with no validation. Here 128 is the maximum, with patience 16, and the best weights are
   restored. Gradient steps use only 80% of the training days (800 of 1000, 2000 of 2500). `val_frac=0`
   reproduces the paper's fixed schedule on all of them.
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

- **Data hunger.** The network has 731 parameters, and very few training days fall in the tail. Expected
  number of days below the 1% quantile:

  | fit | days for gradient steps | below 1% | days for validation | below 1% |
  |---|---|---|---|---|
  | 1000 days | 800 | about 8 | 200 | about 2 |
  | 2500 days | 2000 | about 20 | 500 | about 5 |

  The longer window helps, but 20 points is still few, so the 1% forecast stays noisy. So does early
  stopping. The paper's single-stock networks had exceedances 2.5 to 6 times the target, and pooling 100
  stocks fixed that. Pooling is out of scope here. Initializing the head at the empirical quantiles is the
  main protection: a network that learns little degrades towards historical simulation on its 800 to 2000
  training days.
- **Non-stationarity (the market changes over time).** The network learns "how the recent path maps to the
  tail" from its training window, then stays frozen for 250 days. No window length is ideal:
  - 2500 days (about 10 years) is more likely to contain a crisis, but includes old data that may no
    longer apply.
  - 1000 days (about 4 years) is more current, but may contain no crisis.

  If today's volatility is unlike anything in the window, the network is guessing. Inputs are scaled with
  the window's $\text{sd}$, so they arrive on the wrong scale, and ReLU networks then extrapolate linearly, which
  can be too timid or too wild. A new regime is learned only at the next refit.
- **Uneven history in `qcnn`.** Its first six fits (about six years) use fewer than 2500 days, so early and
  late forecasts do not come from equal amounts of data.
- **Implausible signs.** Nothing forces the 5% quantile to be below zero. An overfitted network can
  forecast a positive quantile, which gives a negative VaR (seen on KO in both variants, section 7).
- **Quantile crossing.** Separately trained quantile networks can produce $\text{VaR}_ {0.01} < \text{VaR}_ {0.05}$. The monotone
  head rules this out by construction. The cost is that the 2.5% and 5% levels are tied to the 1% base
  output. Where the base is badly estimated, the others shift with it.
- **Coverage is not guaranteed.** Minimizing pinball loss on finite, overlapping, non-i.i.d. data does
  not guarantee an $\alpha$ violation rate out of sample. As with every method here, the backtest reports
  the realized rate. Nothing is assumed.
- **Seed sensitivity.** Different seeds give different networks. Results are reproducible for the
  project seed, but the seed-to-seed spread is part of the method's real uncertainty and is not shown
  by a single run. Three more seeds were therefore run for `qcnn` on all symbols (`reports/seeds/`,
  summary in `reports/seeds/compare_seeds.txt`). The pooled results barely move. Per-symbol rankings and
  Newey-West significance do depend on the seed (report, section "The quantile CNN").

## 7. Runtime and a first look

All numbers are for one symbol over the full period: KO, 1980-01-02 to 2026-11-13, 11,814 returns, 10,814
forecasts and 44 refits with the default settings. Development laptop, CPU, 1 thread.

| variant | wall time, KO | one refit | all 20 symbols, one after another (estimate) |
|---|---|---|---|
| `qcnn` (up to 2500 days) | 7.6 min | 2 to 26 s | about 133 min |
| `qcnn_w1000` | 2.9 min | 1.5 to 12 s | about 51 min |

The refit time depends on when early stopping fires. The forward passes take about 0.75 ms each, 8 s per
symbol in total. The 20-symbol figures are estimates, not measurements. They assume every symbol takes as
long per refit as KO (774 refits in all: 44 for each US stock, 24 to 27 for QQQ and the DAX names). Symbols
can run in parallel processes, one thread each.

**GPU (older measurement, 1000-day window only).** On a GTX 1060 a KO run took 2.3 min, against 3.4 min on
CPU when it was first measured. CPU and GPU forecasts differed by more than 0.1% relative on 28% of the days, in
15 of 44 refit blocks. Tiny floating-point differences change which epoch early stopping picks, and from
there the networks diverge. Golden outputs must therefore come from CPU. The 2500-day variant has not been
run on a GPU.

A first look at KO (CPU), as a sanity check only; the backtest module does the real scoring:

| | `qcnn` | `qcnn_w1000` |
|---|---|---|
| violation rate at 1% | 1.21% | 1.74% |
| violation rate at 2.5% | 2.97% | 3.91% |
| violation rate at 5% | 5.79% | 6.75% |
| mean VaR at 1% | 0.0338 | 0.0343 |
| mean VaR at 2.5% | 0.0250 | 0.0241 |
| mean VaR at 5% | 0.0193 | 0.0187 |
| days with a negative VaR at any level | 2 | 4 |
| negative (day, $\alpha$) entries | 2 | 5 |

How to read it:

- Both variants violate too often at every level. `qcnn` is closer to the target on this one symbol. One
  symbol and one seed cannot show whether that holds in general.
- `qcnn` and `qcnn_w1000` give identical forecasts for the first 250 days, because both first fits see the
  same 1000 days with the same seed.
- A negative VaR means the network says that even the bad-case return is a *gain*, which is absurd. For
  `qcnn` they are the 5% level on 1987-12-18 and 1987-12-24. For `qcnn_w1000` they are the 2.5% or 5% level
  on four days in 2018 (2018-02-15 to 2018-06-07).
- They are left visible rather than clipped. Clipping would be a further undocumented deviation, and
  tuning the method on these results would be data snooping.

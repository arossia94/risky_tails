"""Quantile convolutional neural network (QCNN) for one-day-ahead VaR.

After Petnehazi, "Quantile Convolutional Neural Networks for Value at Risk Forecasting",
arXiv:1908.07978. The explainer with every deviation from the paper is
``docs/methods/quantile_cnn.md``.

Architecture (paper, Sec. 3.3): a WaveNet-style stack of causal dilated 1-D convolutions,
``n_layers`` layers of ``channels`` filters, kernel size 2, ReLU, dilation 2**(l-1), followed by
a 1x1 convolution with linear activation. The input is a sequence of standardized log returns;
the output at position t is the forecast of the quantile(s) of the return at t+1.

Here the 1x1 head has one output channel per alpha (one network for all alphas). Quantile
crossing is impossible by construction: the head emits a base quantile for the smallest alpha and
non-negative (softplus) increments for the next ones, which are cumulatively summed.
"""

from __future__ import annotations

import copy
import os
from contextlib import contextmanager
from typing import Any, Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from tailrisk.engine.base import Key, RiskModel


@contextmanager
def _torch_threads(n: int | None):
    """Temporarily set torch's intra-op thread count (None: leave it alone).

    On CPU the float32 reduction order inside convolutions depends on the thread count, so a
    fixed count is needed for bit-identical forecasts across machines with different core counts.
    For this tiny network one thread is also the fastest.
    """
    if n is None:
        yield
        return
    old = torch.get_num_threads()
    torch.set_num_threads(n)
    try:
        yield
    finally:
        torch.set_num_threads(old)


@contextmanager
def _deterministic():
    """Turn on torch's deterministic algorithms for the block, then restore the caller's setting.

    The flag is process-wide; leaving it on would change the behaviour of any later torch code in the
    same process (review finding L3).
    """
    old, old_warn = torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(old, warn_only=old_warn)


def _softplus_inv(y: np.ndarray) -> np.ndarray:
    """Inverse of softplus, for y > 0."""
    y = np.maximum(np.asarray(y, dtype=np.float64), 1e-6)
    return y + np.log(-np.expm1(-y))


def pinball_loss(pred: torch.Tensor, target: torch.Tensor, taus: torch.Tensor) -> torch.Tensor:
    """Mean pinball (quantile) loss, paper eq. (1) up to normalization.

    ``pred`` has shape (B, K, ...) with one channel per quantile level ``taus`` (K,), ``target``
    has shape (B, ...). For u = y - q the loss is tau*u if u >= 0 and (tau-1)*u otherwise.
    """
    u = target.unsqueeze(1) - pred
    t = taus.view(1, -1, *([1] * (pred.dim() - 2)))
    return torch.maximum(t * u, (t - 1.0) * u).mean()


class _QCNNNet(nn.Module):
    """Causal dilated CNN with a monotone multi-quantile head."""

    def __init__(self, n_layers: int, channels: int, kernel_size: int, n_quantiles: int):
        super().__init__()
        self.kernel_size = kernel_size
        self.dilations = [2 ** layer for layer in range(n_layers)]
        self.convs = nn.ModuleList()
        c_in = 1
        for d in self.dilations:
            self.convs.append(nn.Conv1d(c_in, channels, kernel_size, dilation=d))
            c_in = channels
        self.head = nn.Conv1d(channels, n_quantiles, 1)

    @property
    def receptive_field(self) -> int:
        return 1 + (self.kernel_size - 1) * sum(self.dilations)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, L) standardized returns -> (B, K, L) quantiles, ascending in K at every position."""
        h = x.unsqueeze(1)
        for conv, d in zip(self.convs, self.dilations):
            h = F.relu(conv(F.pad(h, ((self.kernel_size - 1) * d, 0))))  # left pad = causal
        z = self.head(h)
        if z.shape[1] == 1:
            return z
        return torch.cumsum(torch.cat([z[:, :1], F.softplus(z[:, 1:])], dim=1), dim=1)


class QuantileCNN(RiskModel):
    """Quantile CNN VaR forecaster (one network for all alphas, refit every ``refit_every`` days).

    Hyperparameters (defaults follow the paper where it specifies them):

    - ``alphas``: quantile levels the network is trained for. ``predict`` raises for any other.
    - ``lookback``: input sequence length (paper: 128). Must be >= the receptive field
      ``1 + (kernel_size - 1) * (2**n_layers - 1)`` (64 for the paper's network).
    - ``train_window``: maximum length of the history given to ``fit`` (None = engine window). Early
      fits get all the history there is, growing to this maximum.
    - ``n_layers``, ``channels``, ``kernel_size``: paper: 6, 8, 2.
    - ``batch_size``: paper: 128. ``max_epochs``: paper trains for exactly 128 epochs.
    - ``lr``, ``rho``, ``eps``: Adadelta settings (paper names Adadelta without settings; these
      are the Keras 2.2 defaults of the time).
    - ``val_frac``: last fraction of the training array held out (chronologically) for early
      stopping; 0 disables early stopping and trains ``max_epochs`` epochs as in the paper.
    - ``patience``: epochs without validation improvement before stopping; the best weights
      are restored.
    - ``init_quantile_bias``: start the head at the unconditional quantiles of the training data.
    - ``device``: training device: "cpu" (default, bit-reproducible across machines), "cuda", or
      "auto" (cuda if available). The trained network is always moved to CPU for ``predict``.
    - ``dtype``: torch dtype for weights and data (float32, as Keras in the paper).
    - ``num_threads``: torch CPU threads used inside fit/predict (restored afterwards). The default
      1 makes CPU output independent of the machine's core count; None leaves torch's setting.

    Determinism: all randomness (weight init, minibatch shuffling) comes from a
    ``torch.Generator`` seeded with ``rng.integers(2**63)``, deterministic algorithms are
    enforced, and on CPU with a fixed thread count the forecasts are bit-identical run to run.
    GPU output is reproducible on the same GPU but not bit-identical to CPU output.
    """

    name = "qcnn"
    measures = ("var",)
    refit_every = 250
    train_window: int | None = 2500
    lookback: int | None = 128

    def __init__(self, alphas: Sequence[float] = (0.01, 0.025, 0.05), *, lookback: int = 128,
                 train_window: int | None = 2500, refit_every: int = 250, n_layers: int = 6,
                 channels: int = 8, kernel_size: int = 2, batch_size: int = 128, max_epochs: int = 128,
                 lr: float = 1.0, rho: float = 0.95, eps: float = 1e-7, val_frac: float = 0.2,
                 patience: int = 16, init_quantile_bias: bool = True, device: str = "cpu",
                 dtype: torch.dtype = torch.float32, num_threads: int | None = 1):
        alphas = tuple(sorted(float(a) for a in alphas))
        if not alphas or not all(0.0 < a < 1.0 for a in alphas) or len(set(alphas)) != len(alphas):
            raise ValueError(f"alphas must be distinct levels in (0, 1), got {alphas}")
        self.alphas = alphas
        self.lookback = int(lookback)
        self.train_window = train_window
        self.refit_every = int(refit_every)
        self.n_layers, self.channels, self.kernel_size = int(n_layers), int(channels), int(kernel_size)
        self.batch_size, self.max_epochs = int(batch_size), int(max_epochs)
        self.lr, self.rho, self.eps = float(lr), float(rho), float(eps)
        if not 0.0 <= val_frac < 1.0:
            raise ValueError("val_frac must be in [0, 1)")
        self.val_frac, self.patience = float(val_frac), int(patience)
        self.init_quantile_bias = bool(init_quantile_bias)
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.dtype = dtype
        self.num_threads = num_threads
        rf =self.receptive_field
        if self.lookback < rf:
            raise ValueError(f"lookback={self.lookback} is shorter than the receptive field {rf}")

    @property
    def receptive_field(self) -> int:
        return 1 + (self.kernel_size - 1) * (2 ** self.n_layers - 1)

    # ------------------------------------------------------------------ training
    def _build(self, gen: torch.Generator, z_train: np.ndarray) -> _QCNNNet:
        net = _QCNNNet(self.n_layers, self.channels, self.kernel_size, len(self.alphas)).to(self.dtype)
        with torch.no_grad():
            for m in [*net.convs, net.head]:  # Keras defaults: glorot_uniform kernels, zero biases
                nn.init.xavier_uniform_(m.weight, generator=gen)
                nn.init.zeros_(m.bias)
            if self.init_quantile_bias:
                q = np.quantile(z_train, self.alphas)
                b = np.concatenate([q[:1], _softplus_inv(np.diff(q))])
                net.head.bias.copy_(torch.tensor(b, dtype=self.dtype))
        return net.to(self.device)

    def fit(self, train: np.ndarray, rng: np.random.Generator) -> Any:
        if self.device.type == "cuda":
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        with _deterministic(), _torch_threads(self.num_threads):
            return self._fit(train, rng)

    def _fit(self, train: np.ndarray, rng: np.random.Generator) -> Any:
        x = np.array(train, dtype=np.float64, copy=True)  # own copy: params never alias the caller's array
        n, L = len(x), self.lookback
        n_val = int(round(self.val_frac * n))
        n_tr = n - n_val
        if n_tr < L + 1 + self.batch_size // 4:
            raise ValueError(f"training array of length {n} too short for lookback={L} and val_frac={self.val_frac}")

        # Standardization statistics from the inner training part only.
        mu = float(x[:n_tr].mean())
        sd = float(x[:n_tr].std(ddof=1))
        sd = sd if sd > 0 else 1.0
        z = (x - mu) / sd

        # Overlapping sequences: input z[i:i+L], target z[i+1:i+L+1] (inputs shifted by one).
        seq = np.lib.stride_tricks.sliding_window_view(z[:n_tr], L + 1)
        X = torch.tensor(seq[:, :-1], dtype=self.dtype, device=self.device)
        Y = torch.tensor(seq[:, 1:], dtype=self.dtype, device=self.device)
        taus = torch.tensor(self.alphas, dtype=self.dtype, device=self.device)
        if n_val:
            # Validation is scored exactly as forecasting: last output of the L returns before each target.
            Xv = torch.tensor(np.lib.stride_tricks.sliding_window_view(z[n_tr - L:n - 1], L),
                              dtype=self.dtype, device=self.device)
            Yv = torch.tensor(z[n_tr:], dtype=self.dtype, device=self.device)

        gen = torch.Generator(device="cpu").manual_seed(int(rng.integers(2 ** 63)))
        net = self._build(gen, z[:n_tr])
        # foreach: one call per update op for all 14 parameter tensors instead of a Python loop over
        # them (same elementwise ops, so bit-identical; on CUDA it is already torch's default).
        opt = torch.optim.Adadelta(net.parameters(), lr=self.lr, rho=self.rho, eps=self.eps, foreach=True)

        best_loss, best_state, best_epoch, wait, epoch = np.inf, None, 0, 0, 0
        for epoch in range(1, self.max_epochs + 1):
            net.train()
            perm = torch.randperm(len(X), generator=gen).to(self.device)
            for start in range(0, len(X), self.batch_size):
                idx = perm[start:start + self.batch_size]
                opt.zero_grad(set_to_none=True)
                loss = pinball_loss(net(X[idx]), Y[idx], taus)
                loss.backward()
                opt.step()
            if not n_val:
                continue
            net.eval()
            with torch.no_grad():
                vloss = float(pinball_loss(net(Xv)[:, :, -1], Yv, taus))
            if vloss < best_loss:
                best_loss, best_state, best_epoch, wait = vloss, copy.deepcopy(net.state_dict()), epoch, 0
            else:
                wait += 1
                if wait >= self.patience:
                    break
        if best_state is not None:
            net.load_state_dict(best_state)
        else:
            best_epoch = epoch
        net = net.to("cpu").eval()  # one-sample forward passes are faster on CPU than on a GPU
        for p in net.parameters():
            p.requires_grad_(False)
        return {"net": net, "mu": mu, "sd": sd, "alphas": self.alphas,
                "best_epoch": best_epoch, "epochs_run": epoch, "val_loss": float(best_loss)}

    # ------------------------------------------------------------------ forecasting
    def quantiles(self, params: Any, recent: np.ndarray) -> np.ndarray:
        """Forecast quantiles (log-return units) for ``params['alphas']``, ascending."""
        L = self.lookback
        r = np.asarray(recent, dtype=np.float64)
        if len(r) < L:
            raise ValueError(f"need {L} recent returns, got {len(r)}")
        z = (r[-L:] - params["mu"]) / params["sd"]
        with torch.no_grad(), _deterministic(), _torch_threads(self.num_threads):
            out = params["net"](torch.tensor(z[None, :], dtype=self.dtype))
        q = out[0, :, -1].to(torch.float64).numpy()
        return params["mu"] + params["sd"] * q

    def predict(self, params: Any, recent: np.ndarray, alphas: Sequence[float]) -> dict[Key, float]:
        trained = np.asarray(params["alphas"])
        cols = []
        for a in alphas:
            hit = np.flatnonzero(np.isclose(trained, a, rtol=0.0, atol=1e-12))
            if not hit.size:
                raise ValueError(f"alpha={a} was not trained; this network covers {tuple(trained)}")
            cols.append(int(hit[0]))
        q = self.quantiles(params, recent)
        return {("var", a): float(-q[c]) for a, c in zip(alphas, cols)}


class QuantileCNNW1000(QuantileCNN):
    """``QuantileCNN`` trained on at most 1000 returns, the window of the other methods.

    Same method and hyperparameters; only the default ``train_window`` differs. Comparing it with
    ``QuantileCNN`` separates the effect of the longer history from the method itself.
    """

    name = "qcnn_w1000"
    train_window: int | None = 1000

    def __init__(self, alphas: Sequence[float] = (0.01, 0.025, 0.05), *,
                 train_window: int | None = 1000, **kwargs: Any):
        super().__init__(alphas, train_window=train_window, **kwargs)

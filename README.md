# Risky Tails

A comparison of tail-risk measures on daily equity returns (private, work in progress) with classical statistical and Machine-Learning methods.

## Data
[paperswithbacktest/Stocks-Daily-Price](https://huggingface.co/datasets/paperswithbacktest/Stocks-Daily-Price)
(Hugging Face). Download with `python -m tailrisk.data` (to be written); raw data is gitignored.

## Measures to compare
1. **VaR** — historical, parametric (Gaussian / Student-t)
2. **ES (CVaR)** — same estimators
3. **HDI-based bound** — lower bound of the highest-density interval of the return distribution. New method proposed in this repo.
4. **Quantile CNN** — Chen et al., [arXiv:1908.07978](https://arxiv.org/pdf/1908.07978)

## Evaluation
Rolling out-of-sample forecasts, scored with Kupiec (unconditional coverage),
Christoffersen (independence), and quantile/pinball loss.

## Open design questions
- HDI lower bound is not a tail quantile: for a mass `m` it differs from the `(1-m)/2` quantile
  whenever the distribution is skewed. Decide which `m` is compared with which VaR level, and
  how to backtest it (coverage of the HDI bound is not `1-alpha` by construction).
- Universe, period, and return definition (log vs simple, split/dividend adjustment).

## Authorship

Developed by Dr. Alejo Nahuel Rossia, with the help of Claude Code.
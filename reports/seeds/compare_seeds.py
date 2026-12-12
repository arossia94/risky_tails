r"""Compare qcnn across the project seed and seeds +1..+3 with the other methods.

    .venv\Scripts\python reports/seeds/compare_seeds.py > reports/seeds/compare_seeds.txt

Needs the main run (reports/forecasts) and run_seeds.py. Writes by_symbol_all_seeds.csv and
dm_all_seeds.csv next to this script.
"""
from pathlib import Path
import numpy as np, pandas as pd
from tailrisk import backtest, config, run
from tailrisk.engine import unflatten

R = Path(__file__).resolve().parents[1]
syms = list(config.UNIVERSE)
returns = run.load_returns(syms)
others = ["historical", "gaussian", "student_t", "hdi_empirical", "hdi_kde", "kde_quantile", "qcnn_w1000"]
fc = {}
for s in syms:
    for m in others:
        fc[(s, m)] = unflatten(pd.read_parquet(R / "forecasts" / s / f"{m}.parquet"))
    fc[(s, "qcnn_s0")] = unflatten(pd.read_parquet(R / "forecasts" / s / "qcnn.parquet"))
    for k in (1, 2, 3):
        fc[(s, f"qcnn_s{k}")] = unflatten(pd.read_parquet(R / "seeds" / f"qcnn_seed+{k}" / "forecasts" / s / "qcnn.parquet"))

# 1. cross-check with the reviewer's seed runs (seeds +1, +2). Only KO and QQQ: the reviewer ran before the
#    forward-filled rows were dropped (2026-12-08), which changes one IBM row in 1982.
rv = pd.read_csv(R / "review_checks" / "out" / "qcnn_seeds.csv")
rv = rv[rv.symbol.isin(["KO", "QQQ"])]
print("Cross-check against reviewer (rate %):")
for _, row in rv[rv.run.str.startswith("seed+")].iterrows():
    k = int(row.run[-1]); f = fc[(row.symbol, f"qcnn_s{k}")]
    v = backtest.violations(returns[row.symbol], f[("var", row.alpha)]).dropna()
    print(f"  {row.symbol} {row.run} a={row.alpha}: reviewer {row.rate_pct:.3f}  mine {100*v.mean():.3f}")

# 2. pooled rate and pinball per method / seed
bt = backtest.backtest_table(returns, fc, ["hdi_empirical", "hdi_kde"])
bt.to_csv(R / "seeds" / "by_symbol_all_seeds.csv", index=False)
g = bt.groupby(["method", "alpha"]).agg(viol=("violations", "sum"), n=("n", "sum"))
g["rate_pct"] = 100 * g.viol / g.n
pin = {}
for (s, m), f in fc.items():
    for a in config.ALPHAS:
        pin.setdefault((m, a), []).append(backtest.pinball_loss(returns[s], f[("var", a)], a).dropna())
g["pinball_x1e4"] = [1e4 * pd.concat(pin[(m, a)]).mean() for m, a in g.index]
print("\nPooled rate and pinball:")
print(g[["rate_pct", "pinball_x1e4"]].unstack("alpha").round(3).to_string())

# 3. pooled DM of each qcnn seed against each other method
dm = backtest.dm_table(returns, fc)
dm.to_csv(R / "seeds" / "dm_all_seeds.csv", index=False)
p = dm[(dm.symbol == "POOLED")]
for col, label in (("dm_p", "Newey-West"), ("ewc_p", "equal-weighted cosine (EWC, B = 16)")):
    print(f"\nPooled DM p-values, {label}, qcnn seeds s0..s3 vs method (sign: + means qcnn better):")
    for a in config.ALPHAS:
        for m in others:
            cells = []
            for k in range(4):
                q = f"qcnn_s{k}"
                r = p[(p.alpha == a) & (((p.method_a == q) & (p.method_b == m)) | ((p.method_a == m) & (p.method_b == q)))].iloc[0]
                better = (r.method_b == q) == (r.dm_stat > 0)
                cells.append(f"{'+' if better else '-'}{r[col]:.3f}")
            print(f"  a={a} vs {m:14s} " + "  ".join(cells))

# 4. per symbol: in how many (symbol, alpha) does qcnn beat each method, per seed
print("\nPer-symbol wins of qcnn on mean pinball (out of 60 symbol-alpha cells):")
pv = bt.pivot_table(index=["symbol", "alpha"], columns="method", values="pinball")
for m in others:
    print(f"  vs {m:14s} " + "  ".join(f"s{k}:{int((pv[f'qcnn_s{k}'] < pv[m]).sum())}" for k in range(4)))

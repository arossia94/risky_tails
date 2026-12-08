r"""Seed sensitivity of the quantile CNN: qcnn on all symbols with three extra engine seeds.

    .venv\Scripts\python reports/seeds/run_seeds.py

Writes reports/seeds/qcnn_seed+<k>/ (forecasts, gitignored, and backtest tables) for seeds
config.SEED + 1, + 2, + 3, one after the other, each with 6 worker processes (about 55 min each on
a 6-core laptop). Compare the seeds with reports/seeds/compare_seeds.py.
"""

import time
from pathlib import Path

from tailrisk import config, run
from tailrisk.methods.qcnn import QuantileCNN

if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    for k in (1, 2, 3):
        t0 = time.perf_counter()
        run.run({"qcnn": QuantileCNN()}, list(config.UNIVERSE), reports_dir=root / f"qcnn_seed+{k}",
                seed=config.SEED + k, n_jobs=6)
        print(f"seed +{k} done in {(time.perf_counter() - t0) / 60:.1f} min", flush=True)

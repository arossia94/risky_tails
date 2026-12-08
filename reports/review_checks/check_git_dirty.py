"""Does manifest.json's git_dirty flag reflect dirty code, or run.py's own output files?

Clones this repository (read-only for the original) into a temporary folder, checks out the commit the
full backtest ran at (d7cc63d), verifies the clone is clean, runs tailrisk.run from the CLONE's source on a
tiny configuration (gaussian, KO, to 1985), and prints the manifest's flag and what git status lists.
Price data are read from the original repo's data/ (not copied).

Run: .venv\\Scripts\\python reports/review_checks/check_git_dirty.py
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
tmp = Path(tempfile.mkdtemp(prefix="rt_review_"))
clone = tmp / "clone"
subprocess.run(["git", "clone", "-q", str(ROOT), str(clone)], check=True)
subprocess.run(["git", "-C", str(clone), "checkout", "-q", "d7cc63d"], check=True)
before = subprocess.run(["git", "-C", str(clone), "status", "--porcelain"], capture_output=True, text=True).stdout
print("clone at d7cc63d, git status --porcelain before the run:", repr(before))

sys.path.insert(0, str(clone / "src"))
import tailrisk.data as data  # noqa: E402

assert Path(data.__file__).resolve().is_relative_to(clone.resolve()), data.__file__
data.RAW_DIR = ROOT / "data" / "raw" / "troveledger"  # read prices from the original checkout
from tailrisk import run  # noqa: E402

run.main(["--methods", "gaussian", "--symbols", "KO", "--end", "1985-12-31"])
man = json.loads((clone / "reports" / "backtest" / "manifest.json").read_text())
after = subprocess.run(["git", "-C", str(clone), "status", "--porcelain"], capture_output=True, text=True).stdout
print("manifest git_dirty:", man["git_dirty"], "commit:", man["git_commit"][:7])
print("git status --porcelain after the run:", repr(after))
print("temporary clone: (under the system temp folder)")

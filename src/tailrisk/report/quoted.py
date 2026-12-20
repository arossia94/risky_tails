"""Numbers the report quotes from the method explainers in ``docs/`` (simulation studies, not backtest output).

Nothing here is typed by hand. Each value is read from a named column of a markdown table in ``docs/``:
the table is found by its header, the rows by a filter, and the value is the minimum or maximum over those
rows (or one cell). The text sentences that state the same numbers (for instance "0.2 to 0.4 points") are
checked against the computed values. The build fails if a table, a column or a sentence is missing or
changed, so an edit of the explainer cannot leave a stale number in the report.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def _read(rel: str) -> str:
    """The file without its ``$`` signs, so a header or sentence matches with or without math notation."""
    return (ROOT / rel).read_text(encoding="utf8").replace("$", "")


def _tables(rel: str) -> list[tuple[list[str], list[list[str]]]]:
    """All pipe tables of a markdown file: (header cells, rows of cells)."""
    out, lines = [], _read(rel).splitlines()
    i = 0
    while i < len(lines):
        if lines[i].strip().startswith("|") and i + 1 < len(lines) and set(lines[i + 1].replace("|", "").strip()) <= set("-: "):
            header = [c.strip() for c in lines[i].strip().strip("|").split("|")]
            rows, j = [], i + 2
            while j < len(lines) and lines[j].strip().startswith("|"):
                rows.append([c.strip() for c in lines[j].strip().strip("|").split("|")])
                j += 1
            out.append((header, rows))
            i = j
        else:
            i += 1
    return out


def _find(rel: str, first_header: str, column: str) -> list[dict[str, str]]:
    """Rows (as dicts) of every table whose first header cell starts with ``first_header`` and that has ``column``."""
    rows = []
    for header, body in _tables(rel):
        if header[0].startswith(first_header) and column in header:
            rows += [dict(zip(header, r)) for r in body]
    if not rows:
        raise RuntimeError(f"{rel}: no table with first header {first_header!r} and column {column!r}")
    return rows


def _num(cell: str) -> float:
    return float(cell.replace("%", "").replace("+", "").strip())


def _require(rel: str, sentence: str) -> None:
    text = " ".join(_read(rel).split())
    if sentence not in text:
        raise RuntimeError(f"{rel}: the sentence {sentence!r} is no longer there")


def quoted() -> dict:
    bt = "docs/methods/backtesting.md"
    hd = "docs/methods/hdi_bound.md"
    out: dict = {}

    cover = _find(bt, "setting", "coverage of 5%")
    wil = [_num(r["coverage of 5%"]) for r in cover if r["interval"] == "Wilson"]
    aut = [_num(r["coverage of 5%"]) for r in cover if r["interval"].startswith("bootstrap, automatic block")]
    out["wilson_cover_lo"], out["wilson_cover_hi"] = f"{min(wil):.1f}%", f"{max(wil):.1f}%"
    out["boot_cover_lo"], out["boot_cover_hi"] = f"{min(aut):.1f}%", f"{max(aut):.1f}%"

    size = _find(bt, "regime durations", "B = 16")
    nw = [_num(r["NW, 22 lags"]) for r in size]
    ewc = [_num(r["B = 16"]) for r in size]  # the B used in the report
    out["nw_size_lo"], out["nw_size_hi"] = f"{min(nw):.1f}%", f"{max(nw):.1f}%"
    out["ewc_size_lo"], out["ewc_size_hi"] = f"{min(ewc):.1f}%", f"{max(ewc):.1f}%"
    _require(bt, "B = 16 keeps the size at or below 7.5%")

    pw = _find(bt, "true rate", "1.3%")[0]
    out["kupiec_power_doc"] = {k: float(v) for k, v in pw.items() if k != "true rate"}  # at about 9,000 days

    gaps = {}
    for r in _find(hd, "law", "gap"):
        law = r["law"].replace("_", "")  # "t_3" in math notation
        if law in ("normal", "t3"):
            gaps[(law, float(r[r"\alpha"].strip("%")) / 100)] = _num(r["gap"]) / 100  # points -> fraction
    if len(gaps) != 6:
        raise RuntimeError("docs/methods/hdi_bound.md: expected the six i.i.d. gaps (normal and t3, three levels)")
    out["hdi_iid_gap"] = gaps
    lo, hi = round(100 * min(gaps.values()), 1), round(100 * max(gaps.values()), 1)
    out["hdi_emp_gap_lo"], out["hdi_emp_gap_hi"] = f"{lo:.1f}", f"{hi:.1f}"
    _require(hd, f"EmpiricalHDI violates {lo:.1f} to {hi:.1f} points more often than its level says")
    return out

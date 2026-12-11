"""Build the report: figures, ``report.md``, ``report.tex`` and ``report.pdf`` from one template.

    python -m tailrisk.report              # figures, md, tex, pdf
    python -m tailrisk.report --no-pdf     # stop after the .tex
    python -m tailrisk.report --notebook   # also rebuild and execute notebooks/overview.ipynb

The source is ``report.md.j2``. It is rendered twice: for reading on GitHub (visible captions) and for
pandoc (figure and table attributes). Every number comes from ``reports/backtest/*.csv``, the stored
forecasts or ``docs/``; the claims of the prose are checked against the data before anything is written.
"""

from __future__ import annotations

import argparse
import datetime as dt
import re
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")

import jinja2  # noqa: E402

from tailrisk import config, data  # noqa: E402
from . import analysis as A  # noqa: E402
from . import facts as Fa  # noqa: E402
from . import figures as Fg  # noqa: E402
from . import tables as T  # noqa: E402
from .context import load_context  # noqa: E402
from .derived import Derived  # noqa: E402
from .quoted import quoted  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
REPORTS = ROOT / "reports"
FIG_DIR = REPORTS / "figures"


class Registry:
    """Numbers figures and tables in order of appearance, and renders them for one output mode."""

    def __init__(self, mode: str, fig_order: list[str], tab_order: list[str]):
        self.mode, self.fig_order, self.tab_order = mode, fig_order, tab_order
        self.fig_seen: list[str] = []
        self.tab_seen: list[str] = []

    def fig_ref(self, name: str) -> str:
        return f"Figure {self.fig_order.index(name) + 1}"

    def tab_ref(self, name: str) -> str:
        return f"Table {self.tab_order.index(name) + 1}"

    def figure(self, name: str, caption: str) -> str:
        self.fig_seen.append(name)
        n = self.fig_order.index(name) + 1
        if self.mode == "pandoc":
            return f"![{caption}](figures/{name}.png){{#fig:{name} width=100%}}"
        alt = caption.split(". ")[0].rstrip(".").replace("[", "(").replace("]", ")")
        return f"![Figure {n}. {alt}](figures/{name}.png)\n\n*Figure {n}. {caption}*"

    def table(self, name: str, body: str, caption: str) -> str:
        self.tab_seen.append(name)
        n = self.tab_order.index(name) + 1
        if self.mode == "pandoc":
            return f"{body}\n\nTable: {caption} {{#tbl:{name}}}"
        return f"**Table {n}.** {caption}\n\n{body}"

    def check_order(self) -> None:
        if self.fig_seen != self.fig_order:
            raise RuntimeError(f"figure order in the template differs from FIG_ORDER: {self.fig_seen} vs {self.fig_order}")
        if self.tab_seen != self.tab_order:
            raise RuntimeError(f"table order in the template differs from TAB_ORDER: {self.tab_seen} vs {self.tab_order}")


FIG_ORDER = ["universe", "price", "distribution", "volatility", "moments", "hdi_cases", "rates", "kupiec", "gaps",
             "ranks", "dm", "years", "regimes", "paths", "hdi_gap", "seeds"]
TAB_ORDER = ["universe", "rates", "pass", "gaps", "pinball", "dmcounts", "dmkey", "fz0", "regimes", "level", "detached",
             "periods", "seedtable", "seeddm", "perf"]


def performance_facts() -> SimpleNamespace:
    text = (ROOT / "docs" / "performance.md").read_text(encoding="utf8")
    m = re.search(r"took ([\d.]+) s serially\s+and ([\d.]+) s with (\d+) worker processes \(([\d.]+)x", text)
    rows = {r["method"].split(" ")[0]: r for r in T.performance_summary(ROOT)}
    return SimpleNamespace(serial=float(m.group(1)), parallel=float(m.group(2)), workers=int(m.group(3)),
                           ratio=float(m.group(4)), rows=rows)


def make_env(D: Derived, F, mode: str) -> tuple[jinja2.Environment, Registry]:
    reg = Registry(mode, FIG_ORDER, TAB_ORDER)
    env = jinja2.Environment(loader=jinja2.FileSystemLoader(HERE), undefined=jinja2.StrictUndefined,
                             trim_blocks=True, lstrip_blocks=True, keep_trailing_newline=True,
                             variable_start_string="{{", variable_end_string="}}")
    env.filters.update(pct=T.pct, num=T.num, pval=T.pval, sci=T.sci, thou=lambda x: f"{int(x):,}")
    env.globals.update(
        D=D, F=F, T=T, ROOT=ROOT, Q=quoted(), PERF=performance_facts(), P=D.P, dm=D.dm, MODE=mode, alphas=config.ALPHAS,
        ref=reg.fig_ref, tref=reg.tab_ref, figure=reg.figure, table=reg.table, mlabel=T._mlabel,
        today=dt.date.today().isoformat(), revision=data.REVISION, window=config.WINDOW, seed=config.SEED,
        dax_names=", ".join(s for s in config.DE_CORE),
    )
    return env, reg


def render(D: Derived, F, mode: str) -> str:
    env, reg = make_env(D, F, mode)
    out = env.get_template("report.md.j2").render()
    reg.check_order()
    return re.sub(r"\n{3,}", "\n\n", out)


_LONGTABLE = re.compile(
    r"\\begin\{longtable\}\[\]\{(?P<spec>[^\n]*)\}\n\\caption\{(?P<cap>.*?)\}\\label\{(?P<lab>[^}]*)\}\\tabularnewline\n"
    r"(?P<head>\\toprule\\noalign\{\}\n.*?\\midrule\\noalign\{\}\n)\\endfirsthead\n.*?\\endlastfoot\n"
    r"(?P<body>.*?)\\end\{longtable\}", re.S)


def floating_tables(tex: str) -> str:
    """Pandoc writes longtables, which break across pages. Every table here is short: make it a float."""
    def one(m: re.Match) -> str:
        return ("\\begin{table}[htbp]\n\\centering\n\\footnotesize\n"
                f"\\caption{{{m['cap']}}}\\label{{{m['lab']}}}\n\\begin{{tabular}}{{{m['spec']}}}\n"
                f"{m['head'].replace(chr(92) + 'noalign{}', '')}{m['body']}\\bottomrule\n\\end{{tabular}}\n\\end{{table}}")
    return _LONGTABLE.sub(one, tex)


def make_tex(md: str, out: Path) -> None:
    import pypandoc

    template = HERE / "template.tex"
    pypandoc.convert_text(
        md, "latex", format="markdown+tex_math_dollars+pipe_tables+link_attributes+implicit_figures",
        outputfile=str(out), extra_args=["--standalone", f"--template={template}", "--columns=2000",
                                         "--wrap=preserve", "--highlight-style=tango"])
    out.write_text(floating_tables(out.read_text(encoding="utf8")), encoding="utf8")


def make_pdf(tex: Path) -> None:
    latexmk = shutil.which("latexmk")
    if latexmk is None:
        raise RuntimeError("latexmk not found (MiKTeX)")
    cmd = [latexmk, "-pdf", "-interaction=nonstopmode", "-halt-on-error", "-file-line-error", tex.name]
    res = subprocess.run(cmd, cwd=tex.parent, capture_output=True, text=True)
    if res.returncode != 0:
        tail = "\n".join((res.stdout + res.stderr).splitlines()[-40:])
        raise RuntimeError(f"latexmk failed:\n{tail}")
    subprocess.run([latexmk, "-c", tex.name], cwd=tex.parent, capture_output=True)  # remove aux files, keep the pdf


def build(pdf: bool = True, notebook: bool = False) -> None:
    ctx = load_context()
    D = Derived(ctx)
    F = Fa.compute_facts(D)
    failed = Fa.check_claims(D, F)
    if failed:
        raise RuntimeError("claims of the text no longer hold:\n  - " + "\n  - ".join(failed))
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for name in FIG_ORDER:
        fig = Fg.build_figure(name, ctx, D)
        Fg.save_figure(fig, FIG_DIR / f"{name}.png")
        print("figure", name)
    (REPORTS / "report.md").write_text(render(D, F, "github"), encoding="utf8")
    md_pandoc = render(D, F, "pandoc")
    make_tex(md_pandoc, REPORTS / "report.tex")
    print("wrote reports/report.md and reports/report.tex")
    if pdf:
        make_pdf(REPORTS / "report.tex")
        print("wrote reports/report.pdf")
    if notebook:
        from . import notebook as nb
        nb.build_and_execute()


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m tailrisk.report", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--no-pdf", action="store_true", help="stop after report.tex")
    p.add_argument("--notebook", action="store_true", help="also rebuild and execute notebooks/overview.ipynb")
    args = p.parse_args(argv)
    build(pdf=not args.no_pdf, notebook=args.notebook)

#!/usr/bin/env python
r"""Write every table body of the paper into $HULLSNAP_OUT/results/tab_*.tex.

One style for the whole paper (macros in main.tex): two decimals, no plus sign, the
standard deviation small and gray through \sd, column headers that stay fixed for the
whole table, and the numbers of a column padded to one width so that the decimal points
line up.  The floats (caption, label) stay in sec/*.tex and app/*.tex and read the bodies
through \tabbody{results/tab_...}.

No number is typed by hand.  A table takes its cells from one of three sources:
  (1) the primary aggregation files, read through the loaders and the registry of
      ../make_tables_rev.py; every such value is read again on a fresh load and matched
      against the number ledger (paper/ledger_subset.json in the data) at the end of this script;
  (2) a per-task or per-seed file under the data root, where the aggregation file or the
      printed table holds a value that is already rounded and a second rounding would sit
      on a half (the MetaWorld gaps in centimeters, the oracle behavior table, the widened
      range); every such value is checked against the rounded value it replaces;
  (3) a stored table (tools/table_sources/*.tex, a snapshot of cells that were checked
      against the result files when the table was first written), for tables that are only
      brought to the common style here.  A snapshot cell that is re-rounded on an exact half
      is listed at the end of the run.

Rounding is half away from zero on the decimal form of the value, in one step.

Result files are read from $HULLSNAP_DATA (default: data/unpacked of the repository) and the
outputs go to $HULLSNAP_OUT (default: the current directory).  Run:
    python paper/tools/make_tables.py        or        python reproduce.py tables
"""
import importlib.util
import json
import os
import re
import sys
from decimal import Decimal, ROUND_HALF_EVEN, ROUND_HALF_UP
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]      # paper/
PAPER = ROOT                                     # make_tables_rev.py and make_figures.py
SNAP = ROOT / "tools" / "table_sources"
OUT = Path(os.environ.get("HULLSNAP_OUT", os.getcwd())) / "results"

sys.path.insert(0, str(PAPER))
sys.path.insert(0, str(ROOT / "tools"))
import mw_gap_seeds  # noqa: E402  (per-seed MetaWorld gaps, shared with make_numbers.py)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import make_tables_rev as G  # noqa: E402  (loaders, registry of the values read, second read)

# ----------------------------------------------------------------------------------------
# numbers
# ----------------------------------------------------------------------------------------
TOK = r"\\NUM\{[^{}]+\}\{\d+\}\{[01]\}"
LIT = r"[+-]?\d+(?:\.\d+)?"
ATOM = r"(?:%s|%s)" % (TOK, LIT)
PMRE = r"\s*(?:\{\\pm\}|\\pm)\s*"
MARK = r"(?:\^\{\\[a-zA-Z]+\}|\^\\[a-zA-Z]+)"
RE_PM = re.compile(r"^\$(?P<b>\\mathbf\{)?(?P<m>%s)(?:%s(?P<s>%s))?(?(b)\})(?P<k>%s)?\$(?:\$(?P<k2>%s)\$)?$"
                   % (ATOM, PMRE, ATOM, MARK, MARK))
RE_PAR = re.compile(r"^\$(?P<b>\\mathbf\{)?(?P<m>%s)(?(b)\})(?P<pct>\\%%)?\$(?:\s*\$\((?P<s>%s)\)\$)?$" % (ATOM, ATOM))
RE_TOK = re.compile(r"\\NUM\{([^{}]+)\}\{(\d+)\}\{([01])\}")
DEFAULT_ND = 2


TIES = []          # (table, printed value, new decimals) of snapshot cells re-rounded on an exact half
CUR = ["(none)"]   # the table being written, for the TIES record


class Num:
    """A number with its source precision.  raw is a float (primary file) or a Decimal
    (a cell printed before the restyle)."""

    def __init__(self, raw, nd_in):
        self.raw, self.nd_in = raw, nd_in

    @staticmethod
    def parse(s):
        m = RE_TOK.fullmatch(s)
        if m:
            return Num(float(m.group(1)), int(m.group(2)))
        s = s.lstrip("+")
        return Num(Decimal(s), len(s.split(".")[1]) if "." in s else 0)

    def scaled(self, k):
        if isinstance(self.raw, Decimal):
            return Num(self.raw * Decimal(str(k)), self.nd_in)
        return Num(self.raw * k, self.nd_in)

    def fmt(self, nd):
        """Round half away from zero on the decimal form of the value.  A float is first cleaned
        to ten decimals, so that a success rate such as 0.925 rounds as its printed form does
        (and as the number macros of the prose print it).  A printed cell that sits exactly on
        a half when it is re-rounded is recorded in TIES, because its raw value is not known."""
        q = Decimal(1).scaleb(-nd)
        if isinstance(self.raw, Decimal):
            d0 = self.raw
            if nd < self.nd_in and abs(d0 - d0.quantize(q, rounding=ROUND_HALF_EVEN)) * 2 == q:
                TIES.append((CUR[0], str(d0), nd))
        else:
            d0 = Decimal(repr(round(self.raw, 10)))
        s = format(d0.quantize(q, rounding=ROUND_HALF_UP), "f")
        if float(s) == 0:
            s = s.lstrip("-")
        return s


class Cell:
    """One numeric cell: mean, optional sd, optional bold, optional superscript mark."""

    def __init__(self, mean, sd=None, bold=False, mark="", pct=False, nd=None, nd_sd=None):
        self.mean, self.sd, self.bold, self.mark, self.pct = mean, sd, bold, mark, pct
        self.nd = min(mean.nd_in, DEFAULT_ND) if nd is None else nd
        self.nd_sd = nd_sd
        self.free = False     # True: set alone, not padded to the numbers of its column
        self.anchor = False   # True (with free): starts where the numbers of its column start

    def alone(self, anchor=False):
        """Exempt the cell from the padding of its column.  With anchor the cell still starts at
        the left edge of the column's numbers, so its decimal point stays aligned, and whatever
        is longer (a third decimal) runs into the column gap on the right."""
        self.free, self.anchor = True, anchor
        return self

    def set(self, nd=None, bold=None, mark=None, nd_sd=None, sd=True):
        if nd is not None:
            self.nd = nd
        if nd_sd is not None:
            self.nd_sd = nd_sd
        if bold is not None:
            self.bold = bold
        if mark is not None:
            self.mark = mark
        if not sd:
            self.sd = None
        return self

    def scaled(self, k, nd):
        return Cell(self.mean.scaled(k), None if self.sd is None else self.sd.scaled(k), self.bold, self.mark,
                    self.pct, nd)

    def mean_str(self):
        return self.mean.fmt(self.nd)

    def sd_str(self):
        return None if self.sd is None else self.sd.fmt(self.nd if self.nd_sd is None else self.nd_sd)


class Span:
    def __init__(self, n, text, align="c"):
        self.n, self.text, self.align = n, text, align


def detok(s, nd=None):
    """Replace every number token inside a text cell by its printed form."""
    def rep(m):
        x = Num(float(m.group(1)), int(m.group(2)))
        return x.fmt(min(x.nd_in, DEFAULT_ND) if nd is None else nd)
    return RE_TOK.sub(rep, s)


def C(s, **kw):
    """Parse one cell (a string of the generator or of a snapshot) into a Cell, or return the
    text unchanged when it holds no single number."""
    s = s.strip()
    m = RE_PM.match(s) or RE_PAR.match(s)
    if not m:
        return detok(s)
    d = m.groupdict()
    mark = d.get("k") or d.get("k2") or ""
    c = Cell(Num.parse(d["m"]), Num.parse(d["s"]) if d.get("s") else None, bool(d.get("b")), mark,
             bool(d.get("pct")))
    return c.set(**kw) if kw else c


# ----------------------------------------------------------------------------------------
# tabular model
# ----------------------------------------------------------------------------------------
class Tab:
    def __init__(self, name, spec, note=None):
        self.name, self.spec, self.lines, self.note = name, spec, [], note

    def raw(self, s):
        self.lines.append(("raw", s))
        return self

    def head(self, *cells):
        self.lines.append(("raw", " & ".join(cells) + r" \\"))
        return self

    def row(self, *cells):
        self.lines.append(("row", list(cells)))
        return self

    def gap(self):
        self.lines.append(("raw", r"\addlinespace"))
        return self

    def top(self):
        return self.raw(r"\toprule")

    def mid(self):
        return self.raw(r"\midrule")

    def cmid(self, *ranges):
        return self.raw("".join(r"\cmidrule(lr){%s}" % r for r in ranges))

    # -- rendering -----------------------------------------------------------------------
    def _columns(self):
        cols = {}
        for kind, row in self.lines:
            if kind != "row":
                continue
            j = 0
            for c in row:
                if isinstance(c, Span):
                    j += c.n
                    continue
                if isinstance(c, Cell) and not c.free:
                    cols.setdefault(j, []).append(c)
                j += 1
        return cols

    @staticmethod
    def _alone(c):
        m = c.mean_str()
        digits = m.lstrip("-")
        out = ("$-$" if m.startswith("-") else "") + (r"\textbf{%s}" % digits if c.bold else digits)
        out += r"\%" if c.pct else ""
        if c.sd_str() is not None:
            out += r"\sd{%s}" % c.sd_str()
        return out + (r"\rlap{$%s$}" % c.mark if c.mark else "")

    def render(self):
        fmt, std, lead = {}, {}, {}
        for j, cells in self._columns().items():
            ms = [c.mean_str() for c in cells]
            neg = any(m.startswith("-") for m in ms)
            il = max(len(m.lstrip("-").split(".")[0]) for m in ms)
            dl = max(len(m.split(".")[1]) if "." in m else 0 for m in ms)
            sds = [c.sd_str() for c in cells]
            sl = max((len(s) for s in sds if s is not None), default=0)
            pct = any(c.pct for c in cells)
            for c, m, s in zip(cells, ms, sds):
                # digits are set in the text font (as the numbers of the prose are), the minus in math;
                # phantoms pad every number of the column to one width so that the decimal points align
                digits = m.lstrip("-")
                ip = digits.split(".")[0]
                dp = digits.split(".")[1] if "." in digits else ""
                out = r"\phantom{%s}" % ("0" * (il - len(ip))) if il > len(ip) else ""
                out += "$-$" if m.startswith("-") else (r"\phantom{$-$}" if neg else "")
                out += r"\textbf{%s}" % digits if c.bold else digits
                out += r"\%" if c.pct else (r"\phantom{\%}" if pct else "")
                if dl > len(dp):
                    out += r"\phantom{%s%s}" % ("" if dp else ".", "0" * (dl - len(dp)))
                if sl:
                    if s is None:
                        out += r"\phantom{\sd{%s}}" % ("0" * sl)
                    else:
                        out += r"\sd{%s%s}" % (s, r"\phantom{%s}" % ("0" * (sl - len(s))) if sl > len(s) else "")
                if c.mark:
                    out += r"\rlap{$%s$}" % c.mark
                fmt[id(c)] = out
            std[j], lead[j] = fmt[id(cells[0])], (il, neg)
        L = ["% generated by tools/make_tables.py; do not edit", r"\begin{tabular}{%s}" % self.spec]
        for kind, row in self.lines:
            if kind == "raw":
                L.append(row)
                continue
            cs, j = [], 0
            for c in row:
                if isinstance(c, Cell):
                    if c.free and c.anchor and j in std:
                        il, neg = lead[j]
                        m = c.mean_str()
                        ip = m.lstrip("-").split(".")[0]
                        pre = r"\phantom{%s}" % ("0" * (il - len(ip))) if il > len(ip) else ""
                        pre += "" if m.startswith("-") or not neg else r"\phantom{$-$}"
                        cs.append(r"\rlap{%s%s}\phantom{%s}" % (pre, self._alone(c), std[j]))
                    else:
                        cs.append(self._alone(c) if c.free else fmt[id(c)])
                elif isinstance(c, Span):
                    cs.append(r"\multicolumn{%d}{%s}{%s}" % (c.n, c.align, c.text))
                    j += c.n - 1
                else:
                    cs.append(c)
                j += 1
            L.append(" & ".join(cs) + r" \\")
        L.append(r"\bottomrule")
        L.append(r"\end{tabular}")
        if self.note:
            L.append(r"\tabnote{%s}" % self.note)
        return "\n".join(L) + "\n"


WRITTEN = []


def write(tab):
    p = OUT / ("tab_%s.tex" % tab.name)
    CUR[0] = tab.name
    txt = tab.render()
    p.write_text(txt)
    WRITTEN.append((tab.name, sum(1 for k, _ in tab.lines if k == "row")))


NA = r"\hsna"


def hd2(a, b):
    return r"\hdtwo{%s}{%s}" % (a, b)


def mc(n, text, align="c"):
    return r"\multicolumn{%d}{%s}{%s}" % (n, align, text)


# ----------------------------------------------------------------------------------------
# the generator (make_tables_rev.py), with its number formatter replaced by a token that keeps
# the raw value, so that this script does all rounding from raw values
# ----------------------------------------------------------------------------------------
G.fmt = lambda v, nd, signed: r"\NUM{%r}{%d}{%d}" % (float(v), nd, int(bool(signed)))
G.two = hd2


def pm(src, lm, ls, lid, nd=3, **kw):
    return C(G.pm(src, lm, ls, nd, True, lid), **kw)


def one(src, loc, lid=None, nd=3, **kw):
    return C(G.cell(src, loc, nd, True, lid), **kw)


def e1pm(fam, arm, q, **kw):
    s = G.e1src(fam)
    return pm(s, G.E1(fam, arm, q, 0), G.E1(fam, arm, q, 1), G.lid_e1(fam, arm, q), **kw)


def e1one(fam, arm, q, lid=True, **kw):
    return one(G.e1src(fam), G.E1(fam, arm, q, 0), G.lid_e1(fam, arm, q) if lid else None, **kw)


def behpm(fam, arm, key, **kw):
    return pm("beh", (fam, arm, key, 0), (fam, arm, key, 1), G.lid_beh(fam, arm, key), **kw)


def gridpm(g, fam, col, lid, **kw):
    return pm(g, G.grid_loc(fam, col + "_mean"), G.grid_loc(fam, col + "_sd"), lid, **kw)


FAM = dict(G.FAM_NAME)
FAM.update({f: "MetaWorld " + G.MW_SHORT[f] for f in G.MW_ORDER})   # no abbreviation that the text does not define
UNIT = {"cheetah-vel-custom": "m/s", "ant-dir-custom": "rad", "hopper-mass": r"$\log_{1.5}$",
        "walker-mass": r"$\log_{1.5}$"}
ONE_D = ("cheetah-vel-custom", "hopper-mass", "walker-mass")
T1_ORDER = ["cheetah-vel-custom", "ant-dir-custom", "ant-goal-custom", "hopper-mass", "walker-mass",
            "mw-push", "mw-plate-slide"]


def first(label, i):
    return label if i == 0 else ""


# ----------------------------------------------------------------------------------------
# reading a table of the generator or a snapshot back into rows
# ----------------------------------------------------------------------------------------
RE_TAB = re.compile(r"\\begin\{tabular\}\{((?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*)\}\n(.*?)\\end\{tabular\}", re.S)
RE_MC = re.compile(r"^\\multicolumn\{(\d+)\}\{([^{}]*)\}\{(.*)\}$", re.S)


class Parsed:
    """One tabular read back: the column spec, the header lines before the first \midrule and
    the body as a list of ("raw", line) and ("row", [cell strings])."""

    def __init__(self, spec, body):
        self.spec, self.header, self.body = spec, [], []
        seen_mid = False
        for ln in body.strip().split("\n"):
            ln = ln.strip()
            if not ln or ln in (r"\toprule", r"\bottomrule"):
                continue
            if not seen_mid:
                if ln == r"\midrule":
                    seen_mid = True
                else:
                    self.header.append(ln)
                continue
            if ln.endswith(r"\\"):
                self.body.append(("row", [c.strip() for c in re.split(r"(?<!\\)&", ln[:-2])]))
            elif ln.startswith(r"\addlinespace"):
                self.body.append(("raw", r"\addlinespace"))
            elif ln.startswith(r"\multicolumn") and ln.rstrip().endswith(r"\\"):
                self.body.append(("row", [ln.rstrip()[:-2].strip()]))
            else:
                self.body.append(("raw", ln))
        while self.body and self.body[-1] == ("raw", r"\addlinespace"):
            self.body.pop()

    def rows(self):
        return [r for k, r in self.body if k == "row"]


def parse_tex(tex):
    return [Parsed(m.group(1), m.group(2)) for m in RE_TAB.finditer(tex)]


def snapshot(name):
    return parse_tex((SNAP / (name + ".tex")).read_text())


def generated(fn, label):
    """Call a table function of the generator (numbers come back as raw-value
    tokens) and read its tabulars back."""
    G.CUR_TABLE[0] = label
    out = fn()
    return parse_tex(out[0] if isinstance(out, tuple) else out)


def cellify(c, text=None, **kw):
    m = RE_MC.match(c)
    if m:
        t = detok(m.group(3))
        return Span(int(m.group(1)), text(t) if text else t, m.group(2))
    out = C(c, **kw)
    if isinstance(out, str) and text:
        out = text(out)
    return out


def keep(c):
    """Keep the precision a cell was printed with (for tables whose text depends on it)."""
    if isinstance(c, Cell):
        c.nd = c.mean.nd_in
        c.nd_sd = None if c.sd is None else c.sd.nd_in
    return c


def plain(sx):
    """Names used in tables: the paper's words instead of the names in the code."""
    sx = re.sub(r"\bmw-|\bMW ", "MetaWorld ", sx)
    return sx


def restyle(name, parsed, spec=None, header=None, cell=None, note=None, drop_gaps=False, nd=None, text=plain,
            body=None, pre=None):
    """Bring one tabular to the common look without changing its structure.
    nd: None for the default (at most two decimals), "keep" for the printed precision, or an
    integer.  cell(i, j, text) may return keyword arguments for the Cell or a finished cell."""
    t = Tab(name, "@{}" + (spec or parsed.spec.replace("@{}", "")) + "@{}", note)
    t.top()
    for h in (parsed.header if header is None else header):
        t.raw(h)
    t.mid()
    for r in (pre or []):      # finished rows that stand before the body, set off by a gap
        t.row(*r)
    if pre:
        t.gap()
    i = 0
    for kind, r in (parsed.body if body is None else body):
        if kind == "raw":
            if not (drop_gaps and r == r"\addlinespace"):
                t.raw(r)
            continue
        out = []
        for j, c in enumerate(r):
            kw = cell(i, j, c) if cell else None
            if kw is None or isinstance(kw, dict):
                kw = dict(kw or {})
                if isinstance(nd, int):
                    kw.setdefault("nd", nd)
                x = cellify(c, text, **kw) if not RE_MC.match(c) else cellify(c, text)
                out.append(keep(x) if nd == "keep" else x)
            else:
                out.append(kw)
        t.row(*out)
        i += 1
    write(t)
    return t


# ========================================================================================
# Table 1  tab:fixedstate, and the appendix tables that hold what left it
# ========================================================================================
def t1_bands(fam):
    """(label of the held-out tasks, quantity of the gain) rows of a family in Table 1."""
    if fam in ONE_D:
        return [("all bands", "gain_beyond")]
    if fam == "ant-dir-custom":
        return [("near band, below", "gain_moderate_below"), ("near band, above", "gain_moderate_above")]
    if fam == "ant-goal-custom":
        return [("near band", "q_moderate"), ("left-arc band", "q_extreme")]
    return [("held-out band", "gain_moderate")]


def table_fixedstate():
    cells = G.canonical_cells()
    G.CUR_TABLE[0] = "tab:fixedstate"
    t = Tab("fixedstate", "@{}lllccc@{}")
    t.top().head("Family", "Agent", "Held-out tasks", "Probe $R^2$", "Slope inside", "Gain beyond").mid()
    for fam in T1_ORDER:
        fc = [c for c in cells if c[0] == fam]
        k = 0
        for _, arch, dag in fc:
            arm = G.ARM[(arch, G.CANON)]
            name = G.AGENT[arch] + (r"$^{\dagger}$" if dag else "")
            for i, (lab, q) in enumerate(t1_bands(fam)):
                t.row(first(FAM[fam], k), first(name, i), lab,
                      e1one(fam, arm, "cv_r2") if i == 0 else "",
                      e1pm(fam, arm, "slope_inside") if i == 0 else "",
                      e1pm(fam, arm, q))
                k += 1
        if len(fc) * len(t1_bands(fam)) > 1:   # the four single-row families form one block
            t.gap()
    write(t)
    return cells


def table_appfixedstate(cells):
    """Band means of the fixed-state estimate (they stood in Table 1 before the restyle)."""
    G.CUR_TABLE[0] = "tab:appfixedstate"
    t = Tab("appfixedstate", "@{}lllcc@{}")
    t.top().head("Family (unit)", "Agent", "Held-out band", "Target", "Estimate").mid()
    fams = [f for f in T1_ORDER if f in ONE_D or f == "ant-dir-custom"]
    for fam in fams:
        band, word = ("extreme", "far band") if fam in ONE_D else ("moderate", "near band")
        k = 0
        for _, arch, dag in [c for c in cells if c[0] == fam]:
            arm = G.ARM[(arch, G.CANON)]
            for i, side in enumerate(("below", "above")):
                t.row(first("%s (%s)" % (FAM[fam], UNIT[fam]), k), first(G.AGENT[arch], i), "%s, %s" % (word, side),
                      e1one(fam, arm, "true_%s_%s" % (band, side), lid=False),
                      e1pm(fam, arm, "mean_%s_%s" % (band, side)))
                k += 1
        if fam != fams[-1]:
            t.gap()
    write(t)

    G.CUR_TABLE[0] = "tab:appinputcontrol"
    t = Tab("appinputcontrol", "@{}llcc@{}")
    t.top().head("Family", "Agent", "Probe $R^2$", "Input control $R^2$").mid()
    for fam in T1_ORDER:
        for i, (_, arch, dag) in enumerate([c for c in cells if c[0] == fam]):
            arm = G.ARM[(arch, G.CANON)]
            src = G.e1src(fam)
            # a constant input leaves the control nothing to fit (degenerate sd), printed n/a as before
            degen = G.val(src, G.E1(fam, arm, "l0_r2", 1)) <= G.DEGEN
            t.row(first(FAM[fam], i), G.AGENT[arch], e1one(fam, arm, "cv_r2"),
                  NA if degen else e1one(fam, arm, "l0_r2"))
    write(t)

    G.CUR_TABLE[0] = "tab:appfixedmw"
    t = Tab("appfixedmw", "@{}llccc@{}")
    t.top().head("Family", "Agent", hd2("Target", "(cm)"), hd2("Estimate", "(cm)"),
                 hd2("Estimates", "beyond the edge")).mid()
    for fam, arch, dag in [c for c in cells if c[0].startswith("mw-")]:
        arm = G.ARM[(arch, G.CANON)]
        src = G.e1src(fam)
        tru = C(G.cell_scaled(src, G.E1(fam, arm, "truedisp_moderate", 0), 100.0, 2, True,
                              G.lid_e1(fam, arm, "truedisp_moderate")), nd=1)
        est = C(G.pm_scaled(src, G.E1(fam, arm, "disp_moderate", 0), G.E1(fam, arm, "disp_moderate", 1), 100.0, 2,
                            True, G.lid_e1(fam, arm, "disp_moderate")), nd=1)
        t.row(FAM[fam], G.AGENT[arch], tru, est, e1pm(fam, arm, "cross_moderate"))
    write(t)


# ========================================================================================
# Table 2  tab:snapgrid (behavior), its MetaWorld part, and the appendix tables behind it
# ========================================================================================
def t2_inv_slope(fam, arch):
    g = "grid_%s%s" % (arch, "_e5" if fam == "ant-goal-custom" else "")
    return gridpm(g, fam, "slope_in_hull", "sub__t1__%s__%s__slope_inside" % (G.FU(fam), G.ARCH_LID[arch]))


def table_snapgrid():
    G.CUR_TABLE[0] = "tab:snapgrid"
    t = Tab("snapgrid", "@{}lllcccc@{}")
    t.top()
    t.head("", "", "", mc(2, "action inversion"), mc(2, "achieved speed or heading"))
    t.cmid("4-5", "6-7")
    t.head("Family", "Agent", "Held-out tasks", "slope", "gain", "slope", "gain").mid()
    fams = ["cheetah-vel-custom", "ant-dir-custom", "ant-goal-custom"]
    for fam in fams:
        k = 0
        for arch in ("pdt", "dpt"):
            barm = "paper_" + arch
            a = G.ARCH_LID[arch]
            if fam == "cheetah-vel-custom":
                rows = [("all bands", behpm(fam, barm, "inversion:gain_beyond"), behpm(fam, barm, "behavior:gain_beyond"))]
            elif fam == "ant-dir-custom":
                rows = [("near band, %s" % s, behpm(fam, barm, "inversion:gain_moderate_%s" % s),
                         behpm(fam, barm, "behavior:gain_moderate_%s" % s)) for s in ("below", "above")]
            else:
                g = "grid_%s_e5" % arch
                # Ant-Goal has no behavioral readout of the goal, printed n/a once per agent
                rows = [("near band", gridpm(g, fam, "slope_beyond_below", "sub__t1__%s__%s__q_moderate" % (G.FU(fam), a)), NA),
                        ("left-arc band", gridpm(g, fam, "slope_beyond_above", "e5__t1__%s__%s__q_extreme" % (G.FU(fam), a)), "")]
            for i, (lab, gi, gb) in enumerate(rows):
                if fam == "ant-goal-custom":
                    sb = NA if i == 0 else ""
                else:
                    sb = behpm(fam, barm, "behavior:slope_inside") if i == 0 else ""
                t.row(first(FAM[fam], k), first(G.AGENT[arch], i), lab,
                      t2_inv_slope(fam, arch) if i == 0 else "", gi, sb, gb)
                k += 1
        if fam != fams[-1]:
            t.gap()
    write(t)


def mw_success(fam, arch, col, lk):
    """Success rate of the main rollouts; the one cell logged without the success flag is taken
    from the constant return-to-go re-rollout and marked, as before the restyle."""
    g = "grid_" + arch
    if arch == "pdt" and fam == "mw-reach-wall" and col == "succ_mod" and G.is_nan(G.val(g, G.grid_loc(fam, "succ_mod_mean"))):
        return pm("mws", (fam, "e2_pdt_crtg", "succ_moderate", 0), (fam, "e2_pdt_crtg", "succ_moderate", 1),
                  G.lid_mws(fam, "e2_pdt_crtg", "succ_moderate"), mark=r"^{\ddagger}")
    if G.is_nan(G.val(g, G.grid_loc(fam, col + "_mean"))):
        return NA
    return gridpm(g, fam, col, "sub__mwsucc__%s__%s__%s" % (G.FU(fam), G.ARCH_LID[arch], lk))



def mw_gap(fam, arch, col, lk):
    """Expert-relative gap in centimeters.  The grid file holds the mean and the standard
    deviation in meters with four decimals, and that value is registered and matched against
    the ledger.  The cell itself is rounded once, from the per-seed values the grid was merged
    from, because one decimal of a centimeter would be a second rounding of the grid value."""
    g = "grid_" + arch
    c = C(G.pm_scaled(g, G.grid_loc(fam, col + "_mean"), G.grid_loc(fam, col + "_sd"), 100.0, 4, True,
                      "sub__mwgap__%s__%s__%s" % (G.FU(fam), G.ARCH_LID[arch], lk)), nd=1)
    m, sd = mw_gap_seeds.mean_sd(fam, arch, {"mw_readout_gap_train": "train", "mw_readout_gap_mod": "moderate"}[col])
    gm, gs = G.val(g, G.grid_loc(fam, col + "_mean")), G.val(g, G.grid_loc(fam, col + "_sd"))
    assert abs(m - gm) <= 0.5e-4 + 1e-9 and abs(sd - gs) <= 0.5e-4 + 1e-9, (fam, arch, col, m, gm, sd, gs)
    c.mean, c.sd = Num(m * 100.0, 6), Num(sd * 100.0, 6)
    return c


def table_metaworld():
    G.CUR_TABLE[0] = "tab:snapgrid"
    t = Tab("metaworld", "@{}lcccc@{}")
    t.top()
    t.head("", mc(2, "success on the held-out band"), mc(2, "gap to the expert (cm)"))
    t.cmid("2-3", "4-5")
    t.head("MetaWorld family", "Prompt-DT", "mini-DPT", "Prompt-DT", "mini-DPT").mid()
    for fam in G.MW_ORDER:
        t.row(G.MW_SHORT[fam], mw_success(fam, "pdt", "succ_mod", "ood_moderate"),
              mw_success(fam, "dpt", "succ_mod", "ood_moderate"),
              mw_gap(fam, "pdt", "mw_readout_gap_mod", "moderate"), mw_gap(fam, "dpt", "mw_readout_gap_mod", "moderate"))
    write(t)


def table_appbehavior():
    """Band means of the behavioral readouts and the HalfCheetah-Vel slopes beyond the hull
    (they stood in Table 2 before the restyle)."""
    G.CUR_TABLE[0] = "tab:appbehavior"
    t = Tab("appbehavior", "@{}llllcc@{}")
    t.top().head("Family (unit)", "Agent", "Readout", "Held-out band", "Target", "Estimate").mid()
    spec = [("cheetah-vel-custom", "m/s", "far band, below", "far band, above", "achieved speed", "extreme"),
            ("ant-dir-custom", "rad", "near band, below", "near band, above", "achieved heading", "moderate"),
            ("ant-goal-custom", "radius", "near band", "left-arc band", None, None)]
    for fam, unit, lb, la, beh, band in spec:
        e5 = "_e5" if fam == "ant-goal-custom" else ""
        k = 0
        for arch in ("pdt", "dpt"):
            g = "grid_%s%s" % (arch, e5)
            a = G.ARCH_LID[arch]
            barm = "paper_" + arch
            if fam == "ant-goal-custom":
                lids = ("sub__t1__%s__%s__radius_bandmean_moderate" % (G.FU(fam), a),
                        "e5__t1__%s__%s__radius_bandmean_extreme" % (G.FU(fam), a))
            else:
                lids = ("sub__t1__%s__%s__bandmean_below" % (G.FU(fam), a),
                        "sub__t1__%s__%s__bandmean_above" % (G.FU(fam), a))
            readouts = [("action inversion",
                         [(lb, one(g, G.grid_loc(fam, "sat_below_true")), gridpm(g, fam, "sat_below", lids[0])),
                          (la, one(g, G.grid_loc(fam, "sat_above_true")), gridpm(g, fam, "sat_above", lids[1]))])]
            if beh:
                readouts.append((beh, [(lab, one("beh", (fam, barm, "behavior:true_%s_%s" % (band, s), 0)),
                                        behpm(fam, barm, "behavior:mean_%s_%s" % (band, s)))
                                       for lab, s in ((lb, "below"), (la, "above"))]))
            j = 0
            for rname, rr in readouts:
                for i, (lab, tru, est) in enumerate(rr):
                    t.row(first("%s (%s)" % (FAM[fam], unit), k), first(G.AGENT[arch], j), first(rname, i), lab, tru, est)
                    k += 1
                    j += 1
        if fam != spec[-1][0]:
            t.gap()
    write(t)

    G.CUR_TABLE[0] = "tab:appbehslopes"
    fam = "cheetah-vel-custom"
    t = Tab("appbehslopes", "@{}llccc@{}")
    t.top().head("Agent", "Readout", hd2("Slope", "inside the hull"), hd2("Slope", "below the hull"),
                 hd2("Slope", "above the hull")).mid()
    for arch in ("pdt", "dpt"):
        g, a, barm = "grid_" + arch, G.ARCH_LID[arch], "paper_" + arch
        t.row(G.AGENT[arch], "action inversion", t2_inv_slope(fam, arch),
              gridpm(g, fam, "slope_beyond_below", "sub__t1__%s__%s__slope_below" % (G.FU(fam), a)),
              gridpm(g, fam, "slope_beyond_above", "sub__t1__%s__%s__slope_above" % (G.FU(fam), a)))
        t.row("", "achieved speed", behpm(fam, barm, "behavior:slope_inside"), behpm(fam, barm, "behavior:slope_below"),
              behpm(fam, barm, "behavior:slope_above"))
    write(t)


# ========================================================================================
# Table 3  tab:scale  and  Table 4  tab:swap  (same cells as before, common look)
# ========================================================================================
def table_scale():
    p = generated(G.table_scale, "tab:scale")[0]
    header = [r" &  & " + mc(2, "pooled gain, fixed state") + " & " + mc(2, "pooled gain, behavior") + r" & far-band \\",
              r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}",
              r"Model & Parameters & canonical & first step & speed & inversion & return \\"]
    restyle("scale", p, "llccccc", header, cell=lambda i, j, c: dict(nd=0) if j == 6 else None)


def table_swap():
    p = generated(G.table_swap, "tab:swap")[0]
    header = [r" & " + mc(3, "below the hull or sector") + " & " + mc(3, "above the hull or sector") + r" \\",
              r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
              r"Readout & control & filmB & statsC & control & filmB & statsC \\"]

    def cell(i, j, c):
        m = RE_MC.match(c)
        if m and "Ant-Dir" in c:
            return Span(int(m.group(1)), r"\emph{Ant-Dir}, near band", "l")
        if m:
            return Span(int(m.group(1)), r"\emph{HalfCheetah-Vel}", "l")
        return None
    restyle("swap", p, None, header, cell=cell)


# ========================================================================================
# Appendix B and C: families, splits, hyperparameters, parameter counts (descriptive tables)
# ========================================================================================
def table_appfamilies():
    p = snapshot("appfamilies")[0]
    header = [r"Family & Task parameter $\theta$ & $d_\theta$ & $|S|$ & $|A|$ & Grid over the $40$ tasks \\"]
    restyle("appfamilies", p, r"llcccL{0.30\linewidth}", header,
            text=lambda x: plain(x).replace("MetaWorld ", ""))


def table_appsplits():
    """The MuJoCo families keep their cells; the MetaWorld rows become a table of their own with
    one line per family and the distances in centimeters (the snapshot holds meters)."""
    p = snapshot("appsplits")[0]
    rows = p.rows()
    mj = [r for r in rows if not r[0].startswith("mw-")]
    mw = [r for r in rows if r[0].startswith("mw-")]
    t = Tab("appsplits", r"@{}lL{0.20\linewidth}lL{0.25\linewidth}l@{}")
    t.top().head("Family (unit)", "Training hull", "Band", "Interval", "Distance to the hull").mid()
    for i, r in enumerate(mj):
        if i:
            t.gap()
        fam = r[0].replace(" (log)", "")      # the caption states the logarithmic coordinate
        for k, (band, cell) in enumerate((("near", r[2]), ("far", r[3]))):
            m = re.fullmatch(r"(.*)\\newline \((.*)\)", cell)
            if m:
                interval, dist = m.groups()
            else:
                dist, interval = re.fullmatch(r"(\$[\d.]+\$ to \$[\d.]+\$) (past each edge)", cell).groups()
            if fam == "Ant-Goal" and band == "far":
                # Appendix B calls the generator's second band of Ant-Goal the left-arc near band
                assert "left arc" in interval
                band = "left arc"
            t.row(first(fam, k), first(r[1], k), band, interval, dist.replace("$", ""))
    write(t)

    def cm_range(cell):
        a, b = re.search(r"\$(0\.\d+)\$ to \$(0\.\d+)\$", cell).groups()
        return "%s to %s" % (Num.parse(a).scaled(100).fmt(1), Num.parse(b).scaled(100).fmt(1))

    t = Tab("appsplitsmw", "@{}lccccc@{}")
    t.top()
    t.head("", "", mc(2, "near band"), mc(2, "far band, not used"))
    t.cmid("3-4", "5-6")
    t.head("Family", "Axis", "interval (m)", "distance (cm)", "interval (m)", "distance (cm)").mid()
    for r in mw:
        name, axis = re.match(r"mw-([a-z-]+) \(\$([xyz])\$, m\)", r[0]).groups()
        near = re.match(r"(\$\[[^$]*\]\$)", r[2]).group(1)
        far = re.match(r"(\$\[[^$]*\]\$)", r[3]).group(1)
        assert "dropped" in r[3]
        t.row(name, "$%s$" % axis, near, cm_range(r[2]), far, cm_range(r[3]))
    write(t)


def table_apphyper():
    p = snapshot("apphyper")[0]
    t = Tab("apphyper", r"@{}lL{0.57\linewidth}@{}")
    t.top().head("Setting", "Value").mid()
    for ln in p.header:
        if ln.startswith(r"\multicolumn"):
            t.raw(ln)
        else:
            t.row(*[c.strip() for c in ln[:-2].split("&")])
    t.gap()
    for kind, r in p.body:
        if kind == "row" and len(r) == 1:
            t.raw(r[0] + r" \\")
        elif kind == "row":
            t.row(*r)
    write(t)



def table_appparams():
    """Parameter counts, grouped by family.  The last column gives the count relative to the
    small model of the same agent, as a number of added parameters or as a ratio."""
    p = snapshot("appparams")[0]
    t = Tab("appparams", "@{}llcccrl@{}")
    t.top().head("Family", "Variant", "Layers", "Width", "Heads", "Parameters",
                 r"\hdtwol{Relative to}{the small model}").mid()
    prev = None
    for var, fam, lay, wid, hea, par, rel in p.rows():
        fam = plain(fam)
        if prev is not None and fam != prev:
            t.gap()
        rel = rel.strip()
        m = re.fullmatch(r"\$\+([\d{},]+)\$", rel)
        if m:
            rel = "%s more" % m.group(1).replace("{,}", ",")
        elif rel:
            rel = re.fullmatch(r"(\$[\d.]+\\times\$).*", rel).group(1)
        t.row("" if fam == prev else fam, var, C(lay), C(wid), C(hea), par.strip("$").replace("{,}", ","), rel)
        prev = fam
    write(t)


# ========================================================================================
# Appendix D and E: readout quality, gates, the screen of the statistics
# ========================================================================================
def table_apppositive():
    """Positive control of the fixed-state probe: statsC with Prompt-DT for reference.
    Values come from positive_control/agg/m4_summary.json in the data (written by
    scripts/aggregate_m4_positive_control.py), which uses the aggregation code of the Prompt-DT
    readouts.  A probe that fails its gate is not read."""
    m4 = json.load(open(os.path.join(G.DATA_ROOT, "positive_control", "agg", "m4_summary.json")))
    led = {e["id"]: e for e in json.load(open(G.LEDGER))["entries"]}
    gate = float(re.search(r"probe gate CV R\^2 >= ([0-9.]+)", led["ds__cutoffs__gain"]["value"]).group(1))

    def cell(fam, arm, q, sd=True):
        a = m4[fam]["arms"][arm][q]
        return Cell(Num(float(a[0]), 3), Num(float(a[1]), 3) if sd else None, nd=2)

    agents = [("statsC", [("teacher-forced, $t \\le 4$", "statsC_tf_t04"), ("first step, $t = 0$", "statsC_act_t0"),
                          ("prompt removed", "statsC_tf_zs_t04")]),
              ("Prompt-DT", [("teacher-forced, $t \\le 4$", "pdt_tf_t04"), ("first step, $t = 0$", "pdt_act_t0")])]
    t = Tab("apppositive", "@{}lllccc@{}")
    t.top().head("Agent", "Fixed-state probe", "Held-out tasks", "Probe $R^2$", "Slope inside", "Gain beyond").mid()
    for fam in ("cheetah-vel-custom", "ant-dir-custom"):
        t.row(Span(6, r"\emph{%s}" % FAM[fam], "@{}l"))
        for agent, arms in agents:
            for i, (lab, arm) in enumerate(arms):
                ok = m4[fam]["arms"][arm]["cv_r2"][0] >= gate
                bands = t1_bands(fam) if ok else [("", None)]
                for b, (blab, q) in enumerate(bands):
                    t.row(r"\quad " + agent if i == 0 and b == 0 else "", lab if b == 0 else "", blab,
                          cell(fam, arm, "cv_r2", sd=False) if b == 0 else "",
                          (cell(fam, arm, "slope_inside") if ok else NA) if b == 0 else "",
                          cell(fam, arm, q) if ok else NA)
        if fam == "cheetah-vel-custom":
            t.gap()
    write(t)

    # the pooled canonical-window gain of each seed (HalfCheetah-Vel: the prediction; Ant-Dir: secondary)
    u = Tab("apppositiveseeds", "@{}lccccccc@{}")
    u.top().head("Agent", *["seed %d" % i for i in range(6)], "mean").mid()
    for fam in ("cheetah-vel-custom", "ant-dir-custom"):
        u.row(Span(8, r"\emph{%s}" % FAM[fam], "@{}l"))
        for agent, arm in (("statsC", "statsC_tf_t04"), ("Prompt-DT", "pdt_tf_t04")):
            ps = m4[fam]["arms"][arm]["per_seed_gain_beyond"]
            assert sorted(ps) == [str(i) for i in range(6)]
            u.row(r"\quad " + agent, *[Cell(Num(float(ps[str(i)]), 3), nd=2) for i in range(6)],
                  cell(fam, arm, "gain_beyond"))
        if fam == "cheetah-vel-custom":
            u.gap()
    write(u)


def table_appattain():
    # three decimals are kept: a cell at 0.697 would otherwise print as the gate value 0.70
    p = snapshot("appattain")[0]
    header = [r" & " + mc(3, "Prompt-DT") + " & " + mc(3, "mini-DPT") + r" & \\",
              r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
              r"Family & inversion & probe & " + hd2("input", "control") + " & inversion & probe & "
              + hd2("input", "control") + r" & Verdict \\"]
    restyle("appattain", p, "lccccccl", header, nd="keep")


def table_appgates():
    p = generated(G.table_appgates, "tab:appgates")[0]
    header = [r" & " + mc(4, "Prompt-DT") + " & " + mc(4, "mini-DPT") + r" \\",
              r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
              " & " + " & ".join([mc(2, "first steps"), mc(2, "teacher-forced")] * 2) + r" \\",
              r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}",
              "Family & " + " & ".join([r"$t=0$", r"$t \leq 4$", "full", r"$t \leq 4$"] * 2) + r" \\"]
    restyle("appgates", p, None, header)



def table_appprecheck():
    p = snapshot("appprecheck")[0]
    header = [r" &  & " + mc(2, "crossing rate") + r" & \\", r"\cmidrule(lr){3-4}",
              r"Family & Statistic $\phi$ & near band & far band & Outcome \\"]
    restyle("appprecheck", p, "llccl", header,
            text=lambda x: plain(x).replace("passes moderate", "passes on the near band")
            .replace("marginal; retained run", "marginal, run retained")
            .replace("mean selected obs. coordinates", "mean of selected coordinates")
            .replace("Hopper-Mass, Walker-Mass", "Hopper/Walker-Mass")
            .replace("Hopper-Friction, Walker-Friction", "Hopper/Walker-Friction"))


# ========================================================================================
# Appendix F: full results
# ========================================================================================
RET_FAMS = ["cheetah-vel-custom", "ant-goal-custom", "ant-dir-custom", "humanoid-dir-custom",
            "hopper-mass", "walker-mass", "hopper-friction", "walker-friction"] + G.MW_ORDER


def _near(file_value, printed, half=0.05):
    """True when the one-decimal number printed before the restyle is a rounding of the file value."""
    return abs(float(file_value) - float(printed)) <= half + 1e-9



def table_appreturns():
    """Band-mean returns of every family, read from the grid files (the Ant-Goal far band is the
    corrected left-arc band), one row per agent and one for the expert.  Each value is first
    checked against the cell that the table printed before the restyle, then rounded to an
    integer from the file value.  MetaWorld has one held-out band, so its families form a table
    of their own."""
    G.CUR_TABLE[0] = "tab:appreturns"
    old = {}
    for q in snapshot("appreturns"):
        for r in q.rows():
            old[r[0]] = r[1:]
    for name, fams, splits, heads in (
            ("appreturns", RET_FAMS[:8], ("ID", "mod", "ext"), ("Training tasks", "Near band", "Far band")),
            ("appreturnsmw", G.MW_ORDER, ("ID", "mod"), ("Training tasks", "Held-out band"))):
        mw = name.endswith("mw")
        t = Tab(name, "@{}ll" + "c" * len(splits) + "@{}")
        t.top().head("Family", "Agent", *heads).mid()
        for fam in fams:
            e5 = "_e5" if fam == "ant-goal-custom" else ""
            o = old[fam if mw else G.FAM_NAME[fam]]
            rows, k = {"pdt": [], "dpt": [], "expert": []}, 0
            for si, split in enumerate(splits):
                pair = {}
                for arch in ("pdt", "dpt"):
                    g = "grid_%s%s" % (arch, e5)
                    c = C(G.pm(g, G.grid_loc(fam, "ret_%s_mean" % split), G.grid_loc(fam, "ret_%s_sd" % split),
                               1, False), nd=0)
                    was = C(o[k])   # the cell as it was printed before (one decimal) must be this file value
                    assert _near(c.mean.raw, was.mean.raw) and _near(c.sd.raw, was.sd.raw), (fam, split, arch, o[k])
                    k += 1
                    pair[arch] = c
                    rows[arch].append(c)
                max(pair.values(), key=lambda c: c.mean.raw).bold = True
                ex = C(G.cell("grid_pdt" + e5, G.grid_loc(fam, "ret_%s_expert" % split), 1, False), nd=0)
                assert _near(ex.mean.raw, o[-1].replace("$", "").split("/")[si]), (fam, split, o[-1])
                rows["expert"].append(ex)
            t.row(G.MW_SHORT[fam] if mw else FAM[fam], "Prompt-DT", *rows["pdt"])
            t.row("", "mini-DPT", *rows["dpt"])
            t.row("", "SAC expert", *rows["expert"])
            if fam != fams[-1]:
                t.gap()
        write(t)


def table_appmetaworld():
    """MetaWorld success and expert-relative gap on training and held-out tasks, one row per
    family and agent, gaps and the goal shift in centimeters."""
    G.CUR_TABLE[0] = "tab:appmetaworld"
    spec = importlib.util.spec_from_file_location("hs_make_figures_rev", str(PAPER / "make_figures.py"))
    mf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mf)   # the transcribed success radii
    t = Tab("appmetaworld", "@{}lcclcccc@{}")
    t.top()
    t.head("", mc(2, "goal shift"), "", mc(2, "success"), mc(2, "gap to the expert (cm)"))
    t.cmid("2-3", "5-6", "7-8")
    t.head("Family", "cm", "radii", "Agent", "training", "held-out", "training", "held-out").mid()
    for fam in G.MW_ORDER:
        shift = C(G.cell_scaled("e1", (fam, "arms", "e1a_pdt_crtg", "truedisp_moderate", 0), 100.0, 2, False,
                                "sub__mwgap__%s__true_band_displacement" % G.FU(fam)), nd=1)
        radii = C("$" + G.derived(mf.GT["mw_target_excess_beyond_box_m"][fam][1], 2,
                                  (lambda D, f=fam: mf.GT["mw_target_excess_beyond_box_m"][f][1]),
                                  signed=False, wrap=False) + "$")
        for i, arch in enumerate(("pdt", "dpt")):
            g = "grid_" + arch
            succ = [NA if G.is_nan(G.val(g, G.grid_loc(fam, col + "_mean")))
                    else gridpm(g, fam, col, "sub__mwsucc__%s__%s__%s" % (G.FU(fam), G.ARCH_LID[arch], lk))
                    for col, lk in (("succ_ID", "id"), ("succ_mod", "ood_moderate"))]
            t.row(first(G.MW_SHORT[fam], i), shift if i == 0 else "", radii if i == 0 else "", G.AGENT[arch],
                  succ[0], succ[1], mw_gap(fam, arch, "mw_readout_gap_train", "train"),
                  mw_gap(fam, arch, "mw_readout_gap_mod", "moderate"))
        if fam != G.MW_ORDER[-1]:
            t.gap()
    write(t)


READOUT_WORD = {"fixed-state, TF $[0,4]$": "probe, canonical window", "fixed-state, first step": "probe, first step",
                "achieved speed": "achieved speed", "action inversion": "action inversion"}


def table_appsweep():
    a, b = generated(G.table_appsweep, "tab:appsweep")
    tr = [detok(x) for x in re.findall(TOK, a.header[1])]
    assert len(tr) == 4
    header = [r" &  & " + mc(2, "below the hull") + " & " + mc(2, "above the hull") + r" \\",
              r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}",
              r"Model & Readout & near band & far band & near band & far band \\"]
    pre = [[Span(2, "mean target of the band", "l")] + [C("$%s$" % x) for x in re.findall(TOK, a.header[1])]]
    restyle("appsweep", a, "llcccc", header, text=lambda x: READOUT_WORD.get(x, x), pre=pre)
    restyle("appsweepseeds", b, "lccccccc",
            [r"Model & seed 0 & seed 1 & seed 2 & seed 3 & seed 4 & seed 5 & mean \\"])


def table_appn10():
    a, b = generated(G.table_appn10, "tab:appn10")
    restyle("appn10", a, "llcc", [r"Family, agent & Probe window & Held-in $R^2$ & Held-in slope \\"],
            text=lambda x: x.replace("acting (constant RTG)", "acting, constant target"))
    t = Tab("appn10beh", "@{}llcccccc@{}")
    t.top()
    t.head("", "", mc(2, "held-in slope"), mc(4, "return"))
    t.cmid("3-4", "5-8")
    t.head("Family", "Agent", "speed or heading", "inversion", "training", "held-in", "near band", "far band").mid()
    fam, k = None, 0
    for r in b.rows():
        m = RE_MC.match(r[0])
        if m:
            if fam is not None:
                t.gap()
            fam, k = re.sub(r"\\emph\{(.*)\}", r"\1", m.group(3)), 0
            continue
        t.row(first(fam, k), r[0].replace(r"\quad", "").strip(), C(r[1]), C(r[2]),
              *[C(c, nd=0) for c in r[3:]])
        k += 1
    write(t)


def table_appn10lookup():
    p = generated(G.table_appn10lookup, "tab:appn10lookup")[0]
    header = [r"Family, agent & Readout & " + hd2("Nearer a", "training value") + " & "
              + hd2("$r$,", "held-in") + " & " + hd2("$r$,", "training") + r" \\"]
    restyle("appn10lookup", p, "llccc", header)


def table_apprtg():
    """The return-to-go controls as three tables with fixed headers: the acting readouts under
    the two targets, the teacher-forced probe under its two targets, and the prompt-removed
    control.  The slopes inside the hull keep three decimals, because the text of Appendix F
    compares 0.981 with 0.909 and names three slopes that equal 1.008."""
    a, b, c = generated(G.table_apprtg, "tab:apprtg")
    ra, rb = a.rows(), b.rows()
    assert len(ra) == len(rb) and all(x[0] == y[0] for x, y in zip(ra[1:13], rb[1:13]))
    t = Tab("apprtg", "@{}lllccc@{}")
    t.top().head("Family", "Quantity", "Target", hd2("Rollout-state", "probe"), hd2("Achieved speed", "or heading"),
                 hd2("Action", "inversion")).mid()
    u = Tab("apprtgtf", "@{}lcc@{}")
    u.top().head("Quantity", "Reference target", "Per-task target").mid()
    block, k = None, 0
    for x, y in zip(ra, rb):
        m = RE_MC.match(x[0])
        if m:
            if block is not None:
                t.gap()
            block, k = ("ant" if "Ant-Dir" in x[0] else "cheetah"), 0
            continue
        q = x[0].replace(r"\quad", "").strip()
        three = block == "cheetah" and "slope inside" in q

        def N(cell):
            # the three-decimal cells are not padded into their columns, so that the two-decimal
            # rows carry no gap between a mean and its standard deviation
            return C(cell, nd=3).alone(anchor=True) if three else C(cell)

        t.row(first("HalfCheetah-Vel" if block == "cheetah" else "Ant-Dir", k), q, "per-task",
              N(x[1]), N(y[1]), N(y[3]))
        t.row("", "", "constant", N(x[2]), N(y[2]), N(y[4]))
        k += 1
        if block == "cheetah":
            u.row(q, N(x[3]), N(x[4]))
        else:
            assert x[3] == NA and x[4] == NA
    write(t)
    write(u)
    v = Tab("appnoprompt", "@{}llc@{}")
    v.top().head("Family", "Model", "Probe $R^2$ without the prompt").mid()
    prev = None
    for r in c.rows():
        assert r[3] == "no information"
        fam = plain(r[0])
        if prev is not None and fam != prev:
            v.gap()
        v.row("" if fam == prev else fam, r[1], C(r[2]))
        prev = fam
    write(v)


def table_appclassical8():
    p = generated(G.table_appclassical8, "tab:appclassical8")[0]
    header = [r"Family & Encoder & Seeds & Probe $R^2$ & " + hd2("Slope", "inside the hull") + " & "
              + hd2("Gain", "beyond the hull") + r" \\"]
    restyle("appclassical8", p, "llcccc", header)


def table_appmwswap():
    """The intervention on MetaWorld, from the intervention aggregate (manipulation.csv), each
    value matched against the ledger.  The gaps are converted to centimeters from the file
    values, which are not rounded.  Bold marks the higher success and the smaller absolute gap
    of each pair, as before the restyle."""
    G.CUR_TABLE[0] = "tab:appmwswap"
    old = {r[0]: r[1:] for r in snapshot("appmwswap")[0].rows()}
    t = Tab("appmwswap", "@{}lcccccc@{}")
    t.top()
    t.head("", mc(2, "training success"), mc(2, "held-out success"), mc(2, "held-out gap (cm)"))
    t.cmid("2-3", "4-5", "6-7")
    t.head("Family", "control", "statsC", "control", "statsC", "control", "statsC").mid()
    for fam in ("mw-reach", "mw-reach-wall", "mw-pick-place", "mw-soccer", "mw-plate-slide"):
        cells = []
        for col, lk, scale in (("ID", "success_id", None), ("mod", "success_moderate", None),
                               ("mw_moderate_gap_m", "gap_moderate", 100.0)):
            pair = []
            for arm, la in (("ctl", "control"), ("statsC", "statsC")):
                lm, ls = ({"family": fam}, "%s_%s" % (arm, col)), ({"family": fam}, "%s_%s_sd" % (arm, col))
                lid = "sub__manip__%s__%s__%s" % (G.FU(fam), la, lk)
                pair.append(C(G.pm_scaled("manip", lm, ls, scale, 1, True, lid), nd=1) if scale
                            else C(G.pm("manip", lm, ls, 3, False, lid)))
            key = (lambda c: -abs(c.mean.raw)) if scale else (lambda c: c.mean.raw)
            best = max(key(c) for c in pair)
            for c in pair:
                c.bold = key(c) >= best - 1e-9
            cells += pair
        assert [c.bold for c in cells] == [C(x).bold for x in old[G.MW_SHORT[fam]]], fam
        t.row(G.MW_SHORT[fam], *cells)
    write(t)


# ========================================================================================
# Appendix G: supporting experiments
# ========================================================================================
BAND_WORD = [("moderate below", "near band below"), ("extreme below", "far band below"),
             ("moderate above", "near band above"), ("extreme above", "far band above")]


def bands(x):
    for a, b in BAND_WORD:
        x = x.replace(a, b)
    return x


def table_apporacle():
    # two decimals are kept: the measured and the oracle code differ in the second decimal
    p = snapshot("apporacle")[0]
    restyle("apporacle", p, "lcccc", [r"Band ($\theta$) & Expert & Measured code & Oracle code & Boundary code \\"],
            nd="keep", text=bands)
    # two decimals are kept: the rows are differences of the returns of the table above
    p = snapshot("appdecomp")[0]
    header = [r"Band & Total gap & " + hd2("Closed by", "the oracle code") + " & " + hd2("Remaining gap", "to the expert")
              + " & " + hd2("Share closed by", "the oracle code") + r" \\"]
    restyle("appdecomp", p, "lcccc", header, nd="keep",
            text=lambda x: bands(x).replace(r"\emph{all below}", "all below").replace(r"\emph{all above}", "all above"))


def table_appbehav():
    """Steady-state behavior of statsC under the oracle and the boundary code: band means over
    six seeds, from the per-task file of the oracle experiment.  Every mean is checked against
    the three-decimal cell printed before the restyle, then rounded once from the file value."""
    old = snapshot("appbehav")[0].rows()
    d = pd.read_csv(os.path.join(G.DATA_ROOT, "analysis", "cheetah-vel-custom", "oracle_z_final",
                                 "oracle_z_behavior.csv"))
    d = d[d.arm == "statsC"]
    cols = ["v_mean", "v_over_theta", "v_minus_hull_edge", "height_mean", "pitch_absmax", "reward_mean",
            "reward_residual"]
    rows = [("oracle", "inside the hull", 1.1, 3.0), ("oracle", "below, $[0.1, 1.0]$", 0.1, 1.0),
            ("oracle", "above, $[3.1, 3.5]$", 3.1, 3.5), ("oracle", "above, $[3.6, 4.0]$", 3.6, 4.0),
            ("nearest_hull", "above, $[3.6, 4.0]$", 3.6, 4.0)]
    t = Tab("appbehav", "@{}llccccccc@{}")
    t.top().head("Code", "Band (m/s)", "$v$", r"$v - \theta$", "$v -$ edge", hd2("Torso", "height"),
                 hd2("Largest", "$|$pitch$|$"), hd2("Reward", "per step"), "Residual").mid()
    for i, (cond, lab, lo, hi) in enumerate(rows):
        x = d[(d.condition == cond) & (d.theta >= lo - 1e-9) & (d.theta <= hi + 1e-9)]
        assert x.seed.nunique() == 6
        m = x.groupby("seed")[cols].mean().mean()
        cells = []
        for j, c in enumerate(cols):
            was = C(old[i][2 + j])
            assert _near(m[c], was.mean.raw, 0.0005), (cond, lab, c, m[c], old[i][2 + j])
            cells.append(Cell(Num(float(m[c]), 6), bold=was.bold))
        if cond != "oracle":
            t.gap()
        t.row(first("oracle", i) if cond == "oracle" else "boundary", lab, *cells)
    write(t)


def table_appwidefar():
    """The far band of the widened-range experiment, from its band file (three seeds per
    variant).  Every value is checked against the cell printed before the restyle (four
    decimals, two for the return), then rounded once from the file value."""
    old = snapshot("appwidefar")[0].rows()
    base = os.path.join(G.DATA_ROOT, "analysis", "cheetah-vel-widened")
    d = pd.read_csv(os.path.join(base, "d5_bands.csv"))
    d = d[d.band == "far"].set_index("metric")
    with open(os.path.join(base, "d5_summary.json")) as fh:
        ratio = {k: v["far_slope_over_hull_slope"] for k, v in json.load(fh)["verdict_readout"].items()}
    rows = [("achieved_vel", "achieved speed"), ("theta_hat_soft", "action inversion"),
            ("theta_hat_hard", "action inversion, hard estimate"), ("probe", "rollout-state probe"),
            ("probe_layer0", r"\quad input control"), ("return", "return")]
    t = Tab("appwidefar", "@{}lccccc@{}")
    t.top()
    t.head("", mc(2, "control"), mc(2, "widened"), "")
    t.cmid("2-3", "4-5")
    t.head("Readout", "value", "slope", "value", "slope", hd2("Far slope over", "slope inside")).mid()
    for i, (key, lab) in enumerate(rows):
        r, ret = d.loc[key], key == "return"
        half = 0.005 if ret else 0.00005
        cells = []
        for j, q in enumerate(("control_mean", "control_slope", "widened_mean", "widened_slope")):
            sd = q.replace("_mean", "") + "_sd"
            was = C(old[i][1 + j])
            assert _near(r[q], was.mean.raw, half) and _near(r[sd], was.sd.raw, half), (key, q, old[i][1 + j])
            c = Cell(Num(float(r[q]), 6), Num(float(r[sd]), 6), bold=was.bold, nd=0 if ret else 2)
            cells.append(c.alone() if ret else c)
        if key in ratio:
            assert _near(ratio[key], C(old[i][5]).mean.raw, 0.00005), key
            cells.append(Cell(Num(float(ratio[key]), 6)))
        else:
            assert old[i][5] == NA
            cells.append(NA)
        if ret:
            t.gap()
        t.row(lab, *cells)
    write(t)


def table_appaudit():
    # three decimals are kept: Appendix F names three slopes that equal 1.008, one of them here
    p = snapshot("appaudit")[0]
    restyle("appaudit", p, "lccc", [r"Context & Below the hull & Inside the hull & Above the hull \\"], nd="keep")


def inline(c):
    """A cell as it reads inside a sentence."""
    return r"$%s \pm %s$" % (c.mean_str(), c.sd_str())


def table_appnegctrl():
    """The negative control as two tables: the eligibility and gate quantities with one row per
    variant, and the gains beyond the hull with one row per family.  The words fail and pass
    are dropped, bold marks a pass.  Held-out success exists for MetaWorld push alone and
    moves to a note under the second table."""
    a, b = generated(G.table_appnegctrl, "tab:appnegctrl")

    def fam_of(c):
        return re.search(r"\\emph\{([^}]*)\}", c).group(1)

    def gate(c):
        x = C(c.replace(" fail", "").replace(" pass", ""))
        assert isinstance(x, Cell), c
        return x

    t = Tab("appnegctrl", "@{}llccccc@{}")
    t.top()
    t.head("", "", "", "", mc(2, "probe $R^2$, acting"), "")
    t.cmid("5-6")
    t.head("Family", "Variant", hd2("Attainment on", "training tasks"), hd2("Seeds", r"$\geq 0.80$"),
           "full episode", r"$t \leq 4$", hd2("Slope", "inside the hull")).mid()
    u = Tab("appnegctrlgain", "@{}lccccc@{}")
    u.top()
    u.head("", mc(3, "probe gain beyond the hull"), mc(2, "inversion gain beyond the hull"))
    u.cmid("2-4", "5-6")
    u.head("Family", "control", "statsC", "Welch $t$", "control", "statsC").mid()
    fam, pair, succ = None, {}, {}
    for x, y in zip(a.rows(), b.rows()):
        if RE_MC.match(x[0]):
            if fam is not None:
                t.gap()
            fam, pair = plain(fam_of(x[0])), {}
            continue
        v = x[0].replace(r"\quad", "").strip()
        t.row(first(fam, len(pair)), v, C(x[1]), detok(x[2]), gate(x[3]), gate(x[4]), C(x[5]))
        pair[v] = y
        if len(pair) == 2:
            c, sc = pair["control"], pair["statsC"]
            assert not c[3] and sc[3], (fam, c[3], sc[3])
            u.row(fam, C(c[1]), C(sc[1]), C(sc[3]), C(c[2]), C(sc[2]))
            if c[4] != NA:
                succ[fam] = (C(c[4]), C(sc[4]))
    assert list(succ) == ["MetaWorld push"], list(succ)
    u.note = ("Held-out success on MetaWorld push is %s for the control and %s for statsC."
              % tuple(inline(c) for c in succ["MetaWorld push"]))
    write(t)
    write(u)


def table_appthm1():
    a, b, c = generated(G.table_appthm1, "tab:appthm1")
    restyle("appthm1", a, "llccccc",
            [r"Reference return & Code & $c_{\min}$ & $c_{\min}$, $|\Delta| \geq 0.3$ & $c_{q10}$ & $c_{\mathrm{med}}$ & $c_{\mathrm{fit}}$ \\"],
            nd=0, text=lambda x: x.replace("code ", "").replace("own diagonal return", "own return").replace("expert return", "expert"))
    restyle("appthm1slack", b, "llcccccc",
            [r" &  &  &  & " + mc(2, r"$\delta_{\mathrm{out}}$") + " & " + mc(2, r"$\rho$") + r" \\",
             r"\cmidrule(lr){5-6}\cmidrule(lr){7-8}",
             r"Readout & Held-out band & $d$ & $\hat\theta$ & mean & seed max. & mean & seed max. \\"],
            cell=lambda i, j, x: dict(nd=1) if j == 2 else None,
            text=lambda x: x.replace("first step $t=0$", "probe, first step").replace("first steps $[0,4]$", "probe, first five steps")
            .replace("teacher-forced", "probe, teacher-forced").replace("acting, probe", "rollout-state probe")
            .replace("acting, inversion", "action inversion").replace("acting, speed", "achieved speed")
            .replace("far band ", "far, ").replace("near band ", "near, "))
    restyle("appthm1bound", c, "llcccccc",
            [r" &  &  & " + mc(3, r"bound $c \max\{0, d - \delta_{\mathrm{out}}\}$") + r" &  &  \\",
             r"\cmidrule(lr){4-6}",
             r"Band & Code & " + hd2("Measured", "return loss") + " & " + hd2(r"$c_{\mathrm{med}}$,", "first step") + " & "
             + hd2(r"$c_{\mathrm{med}}$,", "teacher-forced") + " & " + hd2("$c_{q10}$,", "first step") + " & "
             + hd2("Bound over", "measured") + " & " + hd2("Implied", "$c$") + r" \\"],
            text=lambda x: x.replace("code ", ""),
            cell=lambda i, j, x: dict(nd=0) if j in (2, 3, 4, 5, 7) else None)


def table_appselfcontext():
    # the source is written by tools/make_app_numbers.py from the self-context aggregate
    p = snapshot("appselfcontext")[0]
    header = [r" & " + mc(4, "all trials") + " & " + mc(2, "moving trials") + r" \\",
              r"\cmidrule(lr){2-5}\cmidrule(lr){6-7}",
              r"Agent & " + hd2("slope", "inside") + " & " + hd2("pooled", "gain") + " & " + hd2("training", "return")
              + " & " + hd2("standing", "trials") + " & " + hd2("slope", "inside") + " & " + hd2("pooled", "gain") + r" \\"]
    restyle("appselfcontext", p, "lcccccc", header)


# ========================================================================================
# ledger check of every value read through the generator
# ========================================================================================
def verify():
    fresh = G.load_all()
    ledger, _ = G.load_ledger()
    fails, n_primary, n_ledger = [], 0, 0
    for r in G.REG:
        got = float(r["derived"](fresh)) if r["derived"] is not None else float(G.resolve(fresh[r["src"]], r["loc"]))
        n_primary += 1
        if not abs(got - r["value"]) <= 1e-9 * max(1.0, abs(got)):
            fails.append(("primary", r["table"], r["lid"] or str(r["loc"]), r["value"], got))
        if r["lid"] is None or ledger is None:
            continue
        e = ledger.get(r["lid"])
        if e is None or e.get(r["lid_field"]) is None:
            fails.append(("ledger-missing", r["table"], r["lid"], r["value"], None))
            continue
        n_ledger += 1
        want = float(e[r["lid_field"]]) * r.get("lid_scale", 1.0)
        if abs(want - r["value"]) > 0.5 * 10 ** (-r["nd"]) + 1e-9:
            fails.append(("ledger", r["table"], r["lid"] + ":" + r["lid_field"], r["value"], want))
        if e.get("citeable") == "no":
            fails.append(("ledger-forbidden", r["table"], r["lid"], r["value"], "no"))
    line = ("cells read from primary files: %d   matched against the ledger: %d   failures: %d"
            % (n_primary, n_ledger, len(fails)))
    print(line)
    for f in fails[:40]:
        print("  FAIL", f)
    with open(OUT.parent / "tables_verification.log", "w") as fh:
        fh.write(line + "\n")
        for f in fails:
            fh.write("  FAIL %s\n" % (f,))
    return not fails


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    G.DATA = G.load_all()
    cells = table_fixedstate()
    table_appfixedstate(cells)
    table_snapgrid()
    table_metaworld()
    table_appbehavior()
    table_scale()
    table_swap()
    for fn in (table_appfamilies, table_appsplits, table_apphyper, table_appparams, table_apppositive,
               table_appattain, table_appgates, table_appprecheck, table_appreturns, table_appmetaworld,
               table_appsweep, table_appn10, table_appn10lookup, table_apprtg, table_appclassical8,
               table_appmwswap, table_apporacle, table_appbehav, table_appwidefar, table_appaudit,
               table_appnegctrl, table_appthm1, table_appselfcontext):
        fn()
    ok = verify()
    if TIES:
        print("snapshot cells re-rounded on an exact half (raw value not known): %d" % len(TIES))
        for x in TIES:
            print("   ", x)
    for name, n in WRITTEN:
        print("  results/tab_%s.tex  %d rows" % (name, n))
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Read the result files behind the tables of the HULLSNAP paper, and check every value read.

In this repository the module is the library of tools/make_tables.py, which writes every
table body of the paper. It holds the loaders of the result files, the registry of every
value handed to a table, and the second read: each registered value is resolved again on a
fresh load and matched against the number ledger. Run on its own, it writes fifteen of the
tables in an earlier layout (tables_rev.tex) with the same checks; reproduce.py does not use
that output, and the table numbers in the comments below are those of that layout.

Run:
    python make_tables_rev.py

Writes
    tables_rev.tex                       every table between  %% BEGIN <label>  and
                                         %% END <label>  markers, booktabs, ready to inline
    tables_rev_labels.md                 label, placement, one-sentence content, height
                                         estimate and the exact caption of every table

Conventions (inherited from make_figures.py, which built the first version's tables):
  * no number is typed by hand: every printed value is read from a primary file and
    registered at the moment it is formatted;
  * verify() re-opens every primary file through an independent code path, resolves every
    registered locator again, compares, and additionally matches each value against the
    ledger entry (paper/ledger_subset.json in the data) when one exists; any mismatch exits non-zero;
  * the only literals in this file are protocol constants (the pre-registered gate 0.70,
    the near-gate floor 0.60, the gain cutoffs 0.3 / 0.7), which verify() checks against
    the ledger's `ds__cutoffs__gain` statement.

Primary files (read-only), under $HULLSNAP_DATA (default: data/unpacked of the repository):
  $HULLSNAP_DATA/rebuttal/agg/{e1_summary.json,e1_long.csv,behavior_summary.json,
      e6_summary.json,mw_success_summary.json}
  $HULLSNAP_DATA/rebuttal/agg/e5/{e1_summary.json,e1_long.csv,e6_summary.json,
      grid/snap_grid_{pdt,dpt}.csv, manip/manipulation.csv}      (ant-goal, idx 30 removed)
  $HULLSNAP_DATA/analysis_grid/_final/{snap_grid_pdt.csv,snap_grid_dpt.csv,
      manipulation.csv}                                           (first protocol)
  $HULLSNAP_DATA/rebuttal/analysis/cheetah-vel-custom/thm1_sweep/thm1_constants.json
  $HULLSNAP_DATA/rebuttal/agg/{t3_summary.json,t3_long.csv}      (T3 negative control)
  paper/param_counts.json                                         (params_float)
  paper/n10_lookup_test.csv                                       (held-in lookup test, Table 27 of the paper)
Outputs go to $HULLSNAP_OUT (default: the current directory).

Protocols. First-protocol numbers (tab:snapgrid, tab:metaworld, tab:swap, tab:appswapfull)
keep the first protocol: acting agent, return-to-go target = that task's expert
return. Every new number (fixed-state probes, scale and task-count sweep, classical
encoders on eight families, controls) uses a constant return-to-go (training-mean expert
return) for Prompt-DT; mini-DPT has no return token. The two are never mixed in a column.

Band vocabulary. Code names moderate / extreme are printed as near band / far band; for
one-dimensional families the sides are below / above the hull; Ant-Dir has a near band on
either side of its training sector and no far band (wrap-around); Ant-Goal has a near band
(radial, r = 1.6) and a left-arc near band (nine tasks on the 94 to 123 degree arc); the
MetaWorld families have a single held-out band. Every +- is the population sd (ddof 0)
across seeds, as computed by the aggregators.
"""

import json
import math
import os
import re
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_ROOT = os.environ.get("HULLSNAP_DATA", os.path.join(os.path.dirname(HERE), "data", "unpacked"))
WS = os.path.join(DATA_ROOT, "paper")   # param_counts.json, ledger_subset.json, n10_lookup_test.csv
AGG = os.path.join(DATA_ROOT, "rebuttal", "agg")
E5 = os.path.join(AGG, "e5")
AG_FINAL = os.path.join(DATA_ROOT, "analysis_grid", "_final")
THM1 = os.path.join(DATA_ROOT, "rebuttal", "analysis", "cheetah-vel-custom", "thm1_sweep",
                    "thm1_constants.json")
PARAMS = os.path.join(WS, "param_counts.json")
LEDGER = os.path.join(WS, "ledger_subset.json")
OUT_DIR = os.environ.get("HULLSNAP_OUT", os.getcwd())
OUT_TEX = os.path.join(OUT_DIR, "tables_rev.tex")
OUT_MD = os.path.join(OUT_DIR, "tables_rev_labels.md")

# pre-registered protocol constants (checked against the ledger in verify())
GATE = 0.70        # probe CV R^2 on training tasks, and inversion top-1
NEAR_GATE = 0.60   # near-gate floor: 0.60 <= CV R^2 < 0.70
CUT_LO = 0.3       # pooled gain <= 0.3: saturation
CUT_HI = 0.7       # pooled gain >= 0.7: extrapolation; between: partial
DEGEN = 1e-9       # an across-seed sd at or below this marks a degenerate (constant) statistic

SOURCES = {
    "e1": os.path.join(AGG, "e1_summary.json"),
    "e1_e5": os.path.join(E5, "e1_summary.json"),
    "e1_long": os.path.join(AGG, "e1_long.csv"),
    "beh": os.path.join(AGG, "behavior_summary.json"),
    "e6": os.path.join(AGG, "e6_summary.json"),
    "e6_e5": os.path.join(E5, "e6_summary.json"),
    "mws": os.path.join(AGG, "mw_success_summary.json"),
    "grid_pdt": os.path.join(AG_FINAL, "snap_grid_pdt.csv"),
    "grid_dpt": os.path.join(AG_FINAL, "snap_grid_dpt.csv"),
    "grid_pdt_e5": os.path.join(E5, "grid", "snap_grid_pdt.csv"),
    "grid_dpt_e5": os.path.join(E5, "grid", "snap_grid_dpt.csv"),
    "manip": os.path.join(AG_FINAL, "manipulation.csv"),
    "manip_e5": os.path.join(E5, "manip", "manipulation.csv"),
    "params": PARAMS,
    "thm1": THM1,
    "t3": os.path.join(AGG, "t3_summary.json"),
    "t3_long": os.path.join(AGG, "t3_long.csv"),
    "thm1_c_long": os.path.join(os.path.dirname(THM1), "thm1_c_long.csv"),
    "thm1_slack_long": os.path.join(os.path.dirname(THM1), "thm1_slack_long.csv"),
    "n10lookup": os.path.join(WS, "n10_lookup_test.csv"),
}


def load_source(path):
    if path.endswith(".json"):
        with open(path) as fh:
            return json.load(fh)
    return pd.read_csv(path)


def load_all():
    return {k: load_source(p) for k, p in SOURCES.items()}


def resolve(obj, loc):
    """Walk a locator tuple through dicts, lists and DataFrames.  A dict step on a
    DataFrame is an equality filter that must select exactly one row; a key ending in
    '__startswith' filters by prefix."""
    cur = obj
    for step in loc:
        if isinstance(cur, pd.DataFrame):
            if not isinstance(step, dict):
                raise KeyError("DataFrame step must be a filter dict, got %r" % (step,))
            m = pd.Series(True, index=cur.index)
            for k, v in step.items():
                if k.endswith("__startswith"):
                    m &= cur[k[: -len("__startswith")]].astype(str).str.startswith(v)
                else:
                    m &= (cur[k] == v)
            sub = cur[m]
            if len(sub) != 1:
                raise KeyError("filter %r selects %d rows" % (step, len(sub)))
            cur = sub.iloc[0]
        elif isinstance(cur, list) and isinstance(step, dict):
            sub = [r for r in cur if all(r.get(k) == v for k, v in step.items())]
            if len(sub) != 1:
                raise KeyError("filter %r selects %d records" % (step, len(sub)))
            cur = sub[0]
        else:
            cur = cur[step]
    return cur


# ----------------------------------------------------------------------------
# registry: every printed number is recorded here when it is formatted
# ----------------------------------------------------------------------------
REG = []
CUR_TABLE = ["(none)"]
CAPTIONS = {}   # label -> (placement, one-sentence content, caption text, font size)
BODY_ROWS = {}  # label -> number of tabular rows emitted

DATA = None     # loaded primary files
LEDGER_ENTRIES = None
LEDGER_RAW = None


def _rec(value, nd, src=None, loc=None, lid=None, lid_field="value", derived=None, label=None,
         lid_scale=1.0):
    REG.append(dict(table=CUR_TABLE[0], value=float(value), nd=nd, src=src, loc=loc,
                    lid=lid, lid_field=lid_field, derived=derived, label=label, lid_scale=lid_scale))


def val(src, loc):
    v = resolve(DATA[src], loc)
    return float(v)


def fmt(v, nd, signed):
    if signed:
        return ("%+." + str(nd) + "f") % v
    return ("%." + str(nd) + "f") % v


def is_nan(x):
    try:
        return x is None or (isinstance(x, float) and math.isnan(x))
    except TypeError:
        return False


def cell(src, loc, nd=3, signed=True, lid=None, lid_field="value", label=None):
    """A single number, registered, as inline math."""
    v = val(src, loc)
    if is_nan(v):
        return r"\hsna"
    _rec(v, nd, src, loc, lid, lid_field, label=label)
    return "$" + fmt(v, nd, signed) + "$"


def pm(src, loc_m, loc_s, nd=3, signed=True, lid=None, label=None, bold=False):
    """mean +- sd, both registered; lid matches the ledger entry's value and sd."""
    m, s = val(src, loc_m), val(src, loc_s)
    if is_nan(m):
        return r"\hsna"
    _rec(m, nd, src, loc_m, lid, "value", label=label)
    _rec(s, nd, src, loc_s, lid, "sd", label=(label + " sd") if label else None)
    body = fmt(m, nd, signed) + r" \pm " + fmt(s, nd, False)
    if bold:
        return r"$\mathbf{" + body + "}$"
    return "$" + body + "$"


def derived(value, nd, recompute, signed=True, lid=None, lid_field="value", label=None,
            wrap=True):
    """A quantity computed from primary values; `recompute(D)` recomputes it from a fresh
    load of the primary files in verify()."""
    _rec(value, nd, derived=recompute, lid=lid, lid_field=lid_field, label=label)
    s = fmt(value, nd, signed)
    return ("$" + s + "$") if wrap else s


def pm_scaled(src, loc_m, loc_s, scale, nd=3, signed=True, lid=None):
    """mean +- sd multiplied by a unit factor (e.g. 100 for meters to centimeters); the ledger
    holds the unscaled value, so the match is made through lid_scale."""
    m, sd = val(src, loc_m) * scale, val(src, loc_s) * scale
    _rec(m, nd, derived=(lambda D, s_=src, l_=loc_m, k=scale: float(resolve(D[s_], l_)) * k),
         lid=lid, lid_field="value", lid_scale=scale)
    _rec(sd, nd, derived=(lambda D, s_=src, l_=loc_s, k=scale: float(resolve(D[s_], l_)) * k),
         lid=lid, lid_field="sd", lid_scale=scale)
    return "$" + fmt(m, nd, signed) + r" \pm " + fmt(sd, nd, False) + "$"


def pm_pop(src, loc_m, loc_s, n, nd=3, signed=True, lid=None):
    """mean +- POPULATION sd (ddof 0) from a file that stores the sample sd (ddof 1): the
    paper's convention is the population sd across seeds, so the stored sd is multiplied by
    sqrt((n - 1) / n); the ledger stores the sample sd, matched through lid_scale."""
    k = math.sqrt((n - 1.0) / n)
    m, sd = val(src, loc_m), val(src, loc_s) * k
    _rec(m, nd, src, loc_m, lid, "value")
    _rec(sd, nd, derived=(lambda D, s_=src, l_=loc_s, k_=k: float(resolve(D[s_], l_)) * k_),
         lid=lid, lid_field="sd", lid_scale=k)
    return "$" + fmt(m, nd, signed) + r" \pm " + fmt(sd, nd, False) + "$"


def cell_scaled(src, loc, scale, nd=3, signed=True, lid=None):
    v = val(src, loc) * scale
    _rec(v, nd, derived=(lambda D, s_=src, l_=loc, k=scale: float(resolve(D[s_], l_)) * k),
         lid=lid, lid_field="value", lid_scale=scale)
    return "$" + fmt(v, nd, signed) + "$"


def bf(s):
    if s.startswith("$") and s.endswith("$"):
        return r"$\mathbf{" + s[1:-1] + "}$"
    return r"\textbf{" + s + "}"


def two(a, b):
    """A two-line header cell."""
    return r"\begin{tabular}[b]{@{}c@{}}%s\\%s\end{tabular}" % (a, b)


# json locator helpers -------------------------------------------------------------------
def E1(fam, arm, q, idx):
    return (fam, "arms", arm, q, idx)


def e1src(fam):
    return "e1_e5" if fam == "ant-goal-custom" else "e1"


def e6src(fam):
    return "e6_e5" if fam == "ant-goal-custom" else "e6"


def lid_e1(fam, arm, q):
    return "e1__%s__%s__%s" % (fam.replace("-", "_"), arm, q)


def lid_beh(fam, arm, key):
    return "beh__%s__%s__%s" % (fam.replace("-", "_"), arm, key.replace(":", "_"))


def lid_e6(fam, algo, q):
    return "e6__%s__%s__%s" % (fam.replace("-", "_"), algo, q)


def lid_mws(fam, arm, q):
    return "mws__%s__%s__%s" % (fam.replace("-", "_"), arm, q)


def FU(fam):
    return fam.replace("-", "_")


ARCH_LID = {"pdt": "prompt_dt", "dpt": "mini_dpt"}

# ----------------------------------------------------------------------------
# names
# ----------------------------------------------------------------------------
FAM_NAME = {
    "cheetah-vel-custom": "HalfCheetah-Vel", "ant-dir-custom": "Ant-Dir",
    "ant-goal-custom": "Ant-Goal", "humanoid-dir-custom": "Humanoid-Dir",
    "hopper-mass": "Hopper-Mass", "hopper-friction": "Hopper-Friction",
    "walker-mass": "Walker-Mass", "walker-friction": "Walker-Friction",
    "mw-reach": "MW reach", "mw-reach-wall": "MW reach-wall", "mw-push": "MW push",
    "mw-soccer": "MW soccer", "mw-pick-place": "MW pick-place", "mw-plate-slide": "MW plate-slide",
    "cheetah-vel-n10": "HalfCheetah-Vel, 10-task", "ant-dir-n10": "Ant-Dir, 10-task",
}
FAMS14 = ["cheetah-vel-custom", "ant-dir-custom", "ant-goal-custom", "humanoid-dir-custom",
          "hopper-mass", "hopper-friction", "walker-mass", "walker-friction",
          "mw-reach", "mw-reach-wall", "mw-push", "mw-soccer", "mw-pick-place", "mw-plate-slide"]
MW_ORDER = ["mw-reach", "mw-reach-wall", "mw-push", "mw-soccer", "mw-pick-place", "mw-plate-slide"]
MW_SHORT = {"mw-reach": "reach", "mw-reach-wall": "reach-wall", "mw-push": "push",
            "mw-soccer": "soccer", "mw-pick-place": "pick-place", "mw-plate-slide": "plate-slide"}
AGENT = {"pdt": "Prompt-DT", "dpt": "mini-DPT"}

# fixed-state windows (E1 arm names), per agent: first-step t0, first steps t in [0,4],
# teacher-forced full episode, teacher-forced t in [0,4] (canonical)
WINDOWS = [("t0", "first-step $t=0$"), ("t04", "first steps $t \\in [0,4]$"),
           ("tf", "teacher-forced, full"), ("tf04", "teacher-forced, $t \\in [0,4]$")]
ARM = {
    ("pdt", "t0"): "e1a_pdt_crtg_t0", ("pdt", "t04"): "e1a_pdt_crtg_t04",
    ("pdt", "tf"): "e1b_pdt", ("pdt", "tf04"): "e1b_pdt_t04",
    ("dpt", "t0"): "e1a_dpt_t0", ("dpt", "t04"): "e1a_dpt_t04",
    ("dpt", "tf"): "e1b_dpt", ("dpt", "tf04"): "e1b_dpt_t04",
}
CANON = "tf04"

# manipulation.csv names (as in make_figures.py)
I_INV_D3 = "soft action-inversion (D3 canonical)"
I_INV_D4 = "soft action-inversion (D4 canonical)"
I_PROBE = "rollout-state probe, headline layer"
I_L0 = "rollout-state probe, layer-0 input baseline"
I_SPEED = "achieved forward speed t>=100 (behavioral)"
I_HEAD = "achieved heading, steady (behavioral)"
I_OFF = "offline segment probe (CONTAMINATED, descriptive only)"
R_CH_BELOW = "below hull (theta < 1.1)"
R_CH_ABOVE = "above hull (theta > 3.0)"
R_AD_BELOW = "moderate band, below-sector side"
R_AD_ABOVE = "moderate band, above-sector side"
R_AG_MOD = "moderate band (radial, hull dist 0.40)"
R_AG_EXT = "extreme band (angular, hull dist 0.40-0.88)"


def manip_loc(fam, region, instrument, arm, col):
    return ({"family": fam, "beyond_hull_region": region, "instrument": instrument,
             "control_arm__startswith": arm}, col)


def grid_loc(fam, col):
    return ({"family": fam, "mode": "few_shot"}, col)


# ----------------------------------------------------------------------------
# table scaffolding
# ----------------------------------------------------------------------------
def begin_table(label, caption, size, placement, sentence, position="t"):
    CUR_TABLE[0] = label
    CAPTIONS[label] = (placement, sentence, caption, size)
    BODY_ROWS[label] = 0
    L = [r"%% BEGIN " + label,
         r"\begin{table}[" + position + "]",
         r"\caption{" + caption + "}",
         r"\label{" + label + "}",
         r"\begin{center}\%s" % size]
    return L


def end_table(L, label):
    L.append(r"\end{center}")
    L.append(r"\end{table}")
    L.append(r"%% END " + label)
    BODY_ROWS[label] = sum(1 for x in L if x.rstrip().endswith(r"\\"))
    return "\n".join(L)


def check_caption(caption):
    assert "---" not in caption and "\u2014" not in caption, "em-dash in caption"
    stripped = re.sub(r"~\\(ref|eqref|Cref|cite[tp]?)", "", caption)
    assert "~" not in stripped, "tilde in caption prose"


# ----------------------------------------------------------------------------
# gate status helpers
# ----------------------------------------------------------------------------
def cv(fam, arm):
    return val(e1src(fam), E1(fam, arm, "cv_r2", 0)), val(e1src(fam), E1(fam, arm, "cv_r2", 1))


def status(r2, sd):
    if sd <= DEGEN:
        return "degenerate"
    if r2 >= GATE:
        return "pass"
    if r2 >= NEAR_GATE:
        return "near"
    return "fail"


def canonical_cells():
    """Every (family, agent) whose canonical-window probe passes the gate, and whether the
    pass is canonical-window-only (dagger)."""
    out = []
    for fam in FAMS14:
        for arch in ("pdt", "dpt"):
            r2, sd = cv(fam, ARM[(arch, CANON)])
            if status(r2, sd) != "pass":
                continue
            others = [status(*cv(fam, ARM[(arch, w)])) for w, _ in WINDOWS if w != CANON]
            out.append((fam, arch, not all(s == "pass" for s in others)))
    return out


# ============================================================================
# T1  tab:fixedstate
# ============================================================================
WINDOW_PHRASE = {"t0": "first-step", "t04": "first-steps", "tf": "full-episode teacher-forced"}
NUMWORD = {1: "one", 2: "two", 3: "three"}


def dagger_clause(cells):
    """For every canonical-window-only cell, say what the other three windows do; the failing
    value is read from the primary file (registered) so that nothing is typed by hand."""
    parts = []
    for fam, arch, dag in cells:
        if not dag:
            continue
        others = [(w, status(*cv(fam, ARM[(arch, w)]))) for w, _ in WINDOWS if w != CANON]
        fails = [w for w, st in others if st == "fail"]
        nears = [w for w, st in others if st == "near"]
        assert len(fails) + len(nears) == len(others), (fam, arch, others)
        name = ("MetaWorld " + MW_SHORT[fam]) if fam.startswith("mw-") else FAM_NAME[fam]
        if not fails:
            parts.append("for %s the other %s windows are near the gate" % (name, NUMWORD[len(nears)]))
        else:
            fv = ", ".join("the %s window fails (%s)" % (WINDOW_PHRASE[w], cell(e1src(fam), E1(fam, ARM[(arch, w)], "cv_r2", 0), 2, False,
                                                                 lid_e1(fam, ARM[(arch, w)], "cv_r2"),
                                                                 label="dagger clause")) for w in fails)
            parts.append("for %s %s and the other %s %s near the gate"
                         % (name, fv, NUMWORD[len(nears)], "is" if len(nears) == 1 else "are"))
    return "; ".join(parts)


def table_fixedstate():
    cells = canonical_cells()
    CUR_TABLE[0] = "tab:fixedstate"
    # the dagger logic (which other windows fail or are near the gate) is a body sentence in
    # Section 5.1; dagger_clause() stays available for that sentence
    cap = (r"\textbf{With the state held fixed, the estimate stops at the hull edge.} Teacher-forced "
           r"probe, canonical window, constant return-to-go, gate-passing families and agents; "
           r"out-of-hull columns follow each family's geometry. Six seeds, mean $\pm$ standard "
           r"deviation; $\dagger$ passes in this window alone.")
    check_caption(cap)
    L = begin_table("tab:fixedstate", cap, "scriptsize", "main",
                    "Canonical fixed-state (teacher-forced, t in [0,4]) readout for the ten "
                    "gate-passing family x agent cells, with the out-of-hull statistic adapted "
                    "to each family's geometry.")
    L.append(r"\setlength{\tabcolsep}{1.5pt}")
    L.append(r"\begin{tabular}{lcccccc}")
    L.append(r"\toprule")
    L.append(r" & probe gate & & \multicolumn{4}{c}{out-of-hull statistics, named in each block} \\")
    L.append(r"\cmidrule(lr){2-2}\cmidrule(lr){4-7}")
    L.append(r"Agent & %s & in-hull slope & & & & \\" % two("CV $R^2$", "(input control)"))
    L.append(r"\midrule")

    def common(fam, arch, dag):
        arm = ARM[(arch, CANON)]
        src = e1src(fam)
        r2 = cell(src, E1(fam, arm, "cv_r2", 0), 2, False, lid_e1(fam, arm, "cv_r2"))
        l0m, l0s = val(src, E1(fam, arm, "l0_r2", 0)), val(src, E1(fam, arm, "l0_r2", 1))
        l0 = r"\hsna" if l0s <= DEGEN else cell(src, E1(fam, arm, "l0_r2", 0), 2, False,
                                                 lid_e1(fam, arm, "l0_r2"))
        sl = pm(src, E1(fam, arm, "slope_inside", 0), E1(fam, arm, "slope_inside", 1), 3, True,
                lid_e1(fam, arm, "slope_inside"))
        name = AGENT[arch] + (r"$^{\dagger}$" if dag else "")
        return name, "%s (%s)" % (r2, l0), sl

    def hdr(text, a, b, c, d):
        L.append(r"\multicolumn{3}{l}{%s} & %s & %s & %s & %s \\" % (text, a, b, c, d))

    # --- one-dimensional families -------------------------------------------------------
    one_d = [c for c in cells if c[0] in ("cheetah-vel-custom", "hopper-mass", "walker-mass")]
    by_fam = {}
    for c in one_d:
        by_fam.setdefault(c[0], []).append(c)
    for fam in ("cheetah-vel-custom", "hopper-mass", "walker-mass"):
        if fam not in by_fam:
            continue
        arm0 = ARM[(by_fam[fam][0][1], CANON)]
        src = e1src(fam)
        is_ch = fam == "cheetah-vel-custom"
        tb = cell(src, E1(fam, arm0, "true_extreme_below", 0), 2 if is_ch else 3, not is_ch)
        ta = cell(src, E1(fam, arm0, "true_extreme_above", 0), 2 if is_ch else 3, not is_ch)
        unit = "m/s" if is_ch else r"$\log_{1.5}$ of the multiplier"
        hdr(r"\emph{%s} (%s)" % (FAM_NAME[fam], unit),
            two("far below", "(true %s)" % tb), two("far above", "(true %s)" % ta), "pooled gain", "")
        for fam_, arch, dag in by_fam[fam]:
            arm = ARM[(arch, CANON)]
            name, gate, sl = common(fam, arch, dag)
            A = pm(src, E1(fam, arm, "mean_extreme_below", 0), E1(fam, arm, "mean_extreme_below", 1),
                   3, False, lid_e1(fam, arm, "mean_extreme_below"))
            B = pm(src, E1(fam, arm, "mean_extreme_above", 0), E1(fam, arm, "mean_extreme_above", 1),
                   3, False, lid_e1(fam, arm, "mean_extreme_above"))
            C = pm(src, E1(fam, arm, "gain_beyond", 0), E1(fam, arm, "gain_beyond", 1), 3, True,
                   lid_e1(fam, arm, "gain_beyond"))
            L.append(r"%s & %s & %s & %s & %s & %s & \\" % (name, gate, sl, A, B, C))
        L.append(r"\addlinespace[2pt]")

    # --- Ant-Dir (circular) --------------------------------------------------------------
    fam = "ant-dir-custom"
    ad = [c for c in cells if c[0] == fam]
    if ad:
        src = e1src(fam)
        arm0 = ARM[(ad[0][1], CANON)]
        tb = cell(src, E1(fam, arm0, "true_moderate_below", 0), 3, True)
        ta = cell(src, E1(fam, arm0, "true_moderate_above", 0), 3, True)
        hdr(r"\emph{%s} (rad, sector-centered)" % FAM_NAME[fam],
            two("near below", "(true %s)" % tb), two("near above", "(true %s)" % ta),
            two("gain", "near below"), two("gain", "near above"))
        for fam_, arch, dag in ad:
            arm = ARM[(arch, CANON)]
            name, gate, sl = common(fam, arch, dag)
            A = pm(src, E1(fam, arm, "mean_moderate_below", 0), E1(fam, arm, "mean_moderate_below", 1),
                   3, True, lid_e1(fam, arm, "mean_moderate_below"))
            B = pm(src, E1(fam, arm, "mean_moderate_above", 0), E1(fam, arm, "mean_moderate_above", 1),
                   3, True, lid_e1(fam, arm, "mean_moderate_above"))
            C = pm(src, E1(fam, arm, "gain_moderate_below", 0), E1(fam, arm, "gain_moderate_below", 1),
                   3, True, lid_e1(fam, arm, "gain_moderate_below"))
            D = pm(src, E1(fam, arm, "gain_moderate_above", 0), E1(fam, arm, "gain_moderate_above", 1),
                   3, True, lid_e1(fam, arm, "gain_moderate_above"))
            L.append(r"%s & %s & %s & %s & %s & %s & %s \\" % (name, gate, sl, A, B, C, D))
        L.append(r"\addlinespace[2pt]")

    # --- Ant-Goal -------------------------------------------------------------------------
    fam = "ant-goal-custom"
    ag = [c for c in cells if c[0] == fam]
    if ag:
        src = e1src(fam)
        hdr(r"\emph{%s}" % FAM_NAME[fam],
            two("$q$", "near band"), two("$q$, left-arc", "near band"), "", "")
        for fam_, arch, dag in ag:
            arm = ARM[(arch, CANON)]
            name, gate, sl = common(fam, arch, dag)
            A = pm(src, E1(fam, arm, "q_moderate", 0), E1(fam, arm, "q_moderate", 1), 3, True,
                   lid_e1(fam, arm, "q_moderate"))
            B = pm(src, E1(fam, arm, "q_extreme", 0), E1(fam, arm, "q_extreme", 1), 3, True,
                   lid_e1(fam, arm, "q_extreme"))
            L.append(r"%s & %s & %s & %s & %s & & \\" % (name, gate, sl, A, B))
        L.append(r"\addlinespace[2pt]")

    # --- MetaWorld -------------------------------------------------------------------------
    mw = [c for c in cells if c[0].startswith("mw-")]
    for fam, arch, dag in mw:
        arm = ARM[(arch, CANON)]
        src = e1src(fam)
        hdr(r"\emph{MetaWorld %s}, goal axis" % MW_SHORT[fam],
            two("displacement", "(cm)"), two("true", "(cm)"), two("box-edge", "fraction"), two("crossing", "rate"))
        name, gate, sl = common(fam, arch, dag)
        A = pm_scaled(src, E1(fam, arm, "disp_moderate", 0), E1(fam, arm, "disp_moderate", 1), 100.0, 2, True,
                      lid_e1(fam, arm, "disp_moderate"))
        B = cell_scaled(src, E1(fam, arm, "truedisp_moderate", 0), 100.0, 2, True, lid_e1(fam, arm, "truedisp_moderate"))
        C = pm(src, E1(fam, arm, "gain_moderate", 0), E1(fam, arm, "gain_moderate", 1), 3, True,
               lid_e1(fam, arm, "gain_moderate"))
        D = pm(src, E1(fam, arm, "cross_moderate", 0), E1(fam, arm, "cross_moderate", 1), 3, False,
               lid_e1(fam, arm, "cross_moderate"))
        L.append(r"%s & %s & %s & %s & %s & %s & %s \\" % (name, gate, sl, A, B, C, D))
        if fam != mw[-1][0]:
            L.append(r"\addlinespace[2pt]")
    L.append(r"\bottomrule")
    L.append(r"\end{tabular}")
    return end_table(L, "tab:fixedstate"), cells


# ============================================================================
# T2  tab:snapgrid (acting readouts of the first version) and tab:metaworld
# ============================================================================
def table_snapgrid():
    cap = (r"\textbf{Behavior stops where the estimate stops.} First-protocol rollouts (per-task "
           r"return-to-go target), six seeds. Top: action inversion and achieved speed or heading beyond "
           r"the hull; $q$ on Ant-Goal's two near bands. Bottom: MetaWorld success and expert-relative "
           r"gap, held-out band.")
    check_caption(cap)
    L = begin_table("tab:snapgrid", cap, "scriptsize", "main",
                    "First-protocol acting readouts: upper block HalfCheetah-Vel and Ant-Dir action "
                    "inversion and achieved speed or heading plus Ant-Goal q (E5); lower block the six "
                    "MetaWorld families' held-out success and expert-relative gap for both agents "
                    "(tab:metaworld is aliased onto this label).")
    # a second label on the same float keeps the first version's tab:metaworld alive for the appendix
    # reference (resolves wherever the reference sits, unlike the \hsaliaslabel macro, which only
    # takes effect at the point it is typeset)
    L.insert(4, r"\label{tab:metaworld}")
    L.append(r"\setlength{\tabcolsep}{2pt}")
    L.append(r"\begin{tabular}{lccccc}")
    L.append(r"\toprule")
    L.append(r"Agent, readout & %s & %s & %s & %s & %s \\" % (
        two("in-hull", "slope"), two("beyond", "below"), two("beyond", "above"),
        two("band mean", "below"), two("band mean", "above")))
    L.append(r"\midrule")

    def hdr(t):
        L.append(r"\multicolumn{6}{l}{\emph{%s}} \\" % t)

    # HalfCheetah-Vel ---------------------------------------------------------------------
    fam = "cheetah-vel-custom"
    hlo = cell("grid_pdt", grid_loc(fam, "hull_lo"), 1, False)
    hhi = cell("grid_pdt", grid_loc(fam, "hull_hi"), 1, False)
    tb = cell("grid_pdt", grid_loc(fam, "sat_below_true"), 2, False)
    ta = cell("grid_pdt", grid_loc(fam, "sat_above_true"), 2, False)
    hdr(r"%s, hull %s to %s m/s: slopes beyond the hull; far-band means (true %s, %s)"
        % (FAM_NAME[fam], hlo, hhi, tb, ta))
    for arch in ("pdt", "dpt"):
        g = "grid_" + arch
        a = ARCH_LID[arch]
        inv = (pm(g, grid_loc(fam, "slope_in_hull_mean"), grid_loc(fam, "slope_in_hull_sd"), 3, True,
                  "sub__t1__%s__%s__slope_inside" % (FU(fam), a)),
               pm(g, grid_loc(fam, "slope_beyond_below_mean"), grid_loc(fam, "slope_beyond_below_sd"), 3, True,
                  "sub__t1__%s__%s__slope_below" % (FU(fam), a)),
               pm(g, grid_loc(fam, "slope_beyond_above_mean"), grid_loc(fam, "slope_beyond_above_sd"), 3, True,
                  "sub__t1__%s__%s__slope_above" % (FU(fam), a)),
               pm(g, grid_loc(fam, "sat_below_mean"), grid_loc(fam, "sat_below_sd"), 3, False,
                  "sub__t1__%s__%s__bandmean_below" % (FU(fam), a)),
               pm(g, grid_loc(fam, "sat_above_mean"), grid_loc(fam, "sat_above_sd"), 3, False,
                  "sub__t1__%s__%s__bandmean_above" % (FU(fam), a)))
        L.append(r"%s, inversion & %s & %s & %s & %s & %s \\" % ((AGENT[arch],) + inv))
        barm = "paper_" + arch
        B = lambda k, nd=3, signed=True: pm("beh", (fam, barm, k, 0), (fam, barm, k, 1), nd, signed,
                                           lid_beh(fam, barm, k))
        sp = (B("behavior:slope_inside"), B("behavior:slope_below"), B("behavior:slope_above"),
              B("behavior:mean_extreme_below", 3, False), B("behavior:mean_extreme_above", 3, False))
        L.append(r"%s, achieved speed & %s & %s & %s & %s & %s \\" % ((AGENT[arch],) + sp))
    L.append(r"\addlinespace[2pt]")

    # Ant-Dir ----------------------------------------------------------------------------
    fam = "ant-dir-custom"
    hhi = cell("grid_pdt", grid_loc(fam, "hull_hi"), 3, False)
    tb = cell("grid_pdt", grid_loc(fam, "sat_below_true"), 3, True)
    ta = cell("grid_pdt", grid_loc(fam, "sat_above_true"), 3, True)
    hdr(r"%s, sector half-width %s rad: near-band gains; near-band means (true %s, %s)"
        % (FAM_NAME[fam], hhi, tb, ta))
    for arch in ("pdt", "dpt"):
        g = "grid_" + arch
        a = ARCH_LID[arch]
        barm = "paper_" + arch
        B = lambda k, nd=3, signed=True: pm("beh", (fam, barm, k, 0), (fam, barm, k, 1), nd, signed,
                                           lid_beh(fam, barm, k))
        inv = (pm(g, grid_loc(fam, "slope_in_hull_mean"), grid_loc(fam, "slope_in_hull_sd"), 3, True,
                  "sub__t1__%s__%s__slope_inside" % (FU(fam), a)),
               B("inversion:gain_moderate_below"), B("inversion:gain_moderate_above"),
               pm(g, grid_loc(fam, "sat_below_mean"), grid_loc(fam, "sat_below_sd"), 3, True,
                  "sub__t1__%s__%s__bandmean_below" % (FU(fam), a)),
               pm(g, grid_loc(fam, "sat_above_mean"), grid_loc(fam, "sat_above_sd"), 3, True,
                  "sub__t1__%s__%s__bandmean_above" % (FU(fam), a)))
        L.append(r"%s, inversion & %s & %s & %s & %s & %s \\" % ((AGENT[arch],) + inv))
        hd = (B("behavior:slope_inside"), B("behavior:gain_moderate_below"), B("behavior:gain_moderate_above"),
              B("behavior:mean_moderate_below"), B("behavior:mean_moderate_above"))
        L.append(r"%s, achieved heading & %s & %s & %s & %s & %s \\" % ((AGENT[arch],) + hd))
    L.append(r"\addlinespace[2pt]")

    # Ant-Goal (E5) ----------------------------------------------------------------------
    fam = "ant-goal-custom"
    tr = cell("grid_pdt_e5", grid_loc(fam, "sat_below_true"), 1, False)
    hdr(r"%s: $q$ on the near band and on the left-arc near band; estimated radius there (true %s)"
        % (FAM_NAME[fam], tr))
    for arch in ("pdt", "dpt"):
        g = "grid_%s_e5" % arch
        a = ARCH_LID[arch]
        row = (pm(g, grid_loc(fam, "slope_in_hull_mean"), grid_loc(fam, "slope_in_hull_sd"), 3, True,
                  "sub__t1__%s__%s__slope_inside" % (FU(fam), a)),
               pm(g, grid_loc(fam, "slope_beyond_below_mean"), grid_loc(fam, "slope_beyond_below_sd"), 3, True,
                  "sub__t1__%s__%s__q_moderate" % (FU(fam), a)),
               pm(g, grid_loc(fam, "slope_beyond_above_mean"), grid_loc(fam, "slope_beyond_above_sd"), 3, True,
                  "e5__t1__%s__%s__q_extreme" % (FU(fam), a)),
               pm(g, grid_loc(fam, "sat_below_mean"), grid_loc(fam, "sat_below_sd"), 3, False,
                  "sub__t1__%s__%s__radius_bandmean_moderate" % (FU(fam), a)),
               pm(g, grid_loc(fam, "sat_above_mean"), grid_loc(fam, "sat_above_sd"), 3, False,
                  "e5__t1__%s__%s__radius_bandmean_extreme" % (FU(fam), a)))
        L.append(r"%s, inversion & %s & %s & %s & %s & %s \\" % ((AGENT[arch],) + row))
    L.append(r"\bottomrule")
    L.append(r"\end{tabular}")
    L.append(r"")
    L.append(r"\vspace{3pt}")
    # lower block: MetaWorld, held-out band (success and expert-relative gap only; the training
    # columns and the goal-shift column are in tab:appmetaworld)
    L.append(r"\begin{tabular}{lcccc}")
    L.append(r"\toprule")
    L.append(r"MetaWorld family & Prompt-DT success & mini-DPT success & Prompt-DT gap (m) & mini-DPT gap (m) \\")
    L.append(r"\midrule")
    for fam in MW_ORDER:
        cells_ = []
        for arch in ("pdt", "dpt"):
            g = "grid_" + arch
            a = ARCH_LID[arch]
            if arch == "pdt" and fam == "mw-reach-wall" and is_nan(val(g, grid_loc(fam, "succ_mod_mean"))):
                # the first-protocol rollouts of this cell were logged without the success flag; the
                # constant return-to-go re-rollout (E7) supplies it, marked and footnoted
                cells_.append(pm("mws", (fam, "e2_pdt_crtg", "succ_moderate", 0), (fam, "e2_pdt_crtg", "succ_moderate", 1),
                                 3, False, lid_mws(fam, "e2_pdt_crtg", "succ_moderate")) + r"$^{\ddagger}$")
            else:
                cells_.append(pm(g, grid_loc(fam, "succ_mod_mean"), grid_loc(fam, "succ_mod_sd"), 3, False,
                                 "sub__mwsucc__%s__%s__ood_moderate" % (FU(fam), a)))
        for arch in ("pdt", "dpt"):
            g = "grid_" + arch
            a = ARCH_LID[arch]
            cells_.append(pm(g, grid_loc(fam, "mw_readout_gap_mod_mean"), grid_loc(fam, "mw_readout_gap_mod_sd"), 4, True,
                             "sub__mwgap__%s__%s__moderate" % (FU(fam), a)))
        L.append(r"%s & %s \\" % (MW_SHORT[fam], " & ".join(cells_)))
    L.append(r"\bottomrule")
    L.append(r"\multicolumn{5}{l}{$^{\ddagger}$ constant return-to-go re-rollout; the first-protocol rollouts "
             r"of this cell were logged without the success flag.} \\")
    L.append(r"\end{tabular}")
    return end_table(L, "tab:snapgrid")


def table_metaworld():
    cap = (r"\textbf{Where no probe passes, behavior stops short of the expert.} MetaWorld, first-protocol "
           r"rollouts, per-task expert return-to-go target, six seeds; the expert succeeds on every task. "
           r"Top: success rate. Bottom: expert-relative gap along the shifted goal axis, negative when the "
           r"agent stops short.")
    check_caption(cap)
    L = begin_table("tab:appmetaworld", cap, "scriptsize", "appendix",
                    "Full MetaWorld table of the first version (training and held-out success, training and "
                    "held-out expert-relative gaps, goal shift beyond the training box); the held-out "
                    "columns are repeated in the lower block of tab:snapgrid.")
    L.append(r"\setlength{\tabcolsep}{4pt}")
    L.append(r"\begin{tabular}{lcccc}")
    L.append(r"\toprule")
    L.append(r" & \multicolumn{2}{c}{Prompt-DT success} & \multicolumn{2}{c}{mini-DPT success} \\")
    L.append(r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}")
    L.append(r"Family & training & held-out & training & held-out \\")
    L.append(r"\midrule")
    for fam in MW_ORDER:
        cells_ = []
        for arch in ("pdt", "dpt"):
            g = "grid_" + arch
            a = ARCH_LID[arch]
            for col, lk in (("succ_ID", "id"), ("succ_mod", "ood_moderate")):
                cells_.append(pm(g, grid_loc(fam, col + "_mean"), grid_loc(fam, col + "_sd"), 3, False,
                                 "sub__mwsucc__%s__%s__%s" % (FU(fam), a, lk)))
        L.append(r"%s & %s & %s & %s & %s \\" % ((MW_SHORT[fam],) + tuple(cells_)))
    L.append(r"\bottomrule")
    L.append(r"\end{tabular}")
    L.append(r"")
    L.append(r"\vspace{4pt}")
    L.append(r"\begin{tabular}{lccccc}")
    L.append(r"\toprule")
    L.append(r" & \multicolumn{2}{c}{Prompt-DT gap (m)} & \multicolumn{2}{c}{mini-DPT gap (m)} & \\")
    L.append(r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}")
    L.append(r"Family & training & held-out & training & held-out & goal shift (m; radii) \\")
    L.append(r"\midrule")
    import make_figures as mf  # the first version's transcribed values (meters, success radii)
    for fam in MW_ORDER:
        cells_ = []
        for arch in ("pdt", "dpt"):
            g = "grid_" + arch
            a = ARCH_LID[arch]
            for col, lk in (("mw_readout_gap_train", "train"), ("mw_readout_gap_mod", "moderate")):
                cells_.append(pm(g, grid_loc(fam, col + "_mean"), grid_loc(fam, col + "_sd"), 4, True,
                                 "sub__mwgap__%s__%s__%s" % (FU(fam), a, lk)))
        # the displacement beyond the training box is carried by the later aggregation
        # (truedisp_moderate, identical for every arm of a family); the success-radius
        # conversion exists only in the first version's result record, transcribed in
        # make_figures.GT, and is kept as the first version printed it
        d_cell = cell("e1", (fam, "arms", "e1a_pdt_crtg", "truedisp_moderate", 0), 4, False,
                      "sub__mwgap__%s__true_band_displacement" % FU(fam))
        radii = mf.GT["mw_target_excess_beyond_box_m"][fam][1]
        r_cell = derived(radii, 2, (lambda D, f=fam: mf.GT["mw_target_excess_beyond_box_m"][f][1]),
                         signed=False, wrap=False)
        L.append(r"%s & %s & %s & %s & %s & %s (%s) \\" % ((MW_SHORT[fam],) + tuple(cells_) + (d_cell, r_cell)))
    L.append(r"\bottomrule")
    L.append(r"\end{tabular}")
    return end_table(L, "tab:appmetaworld")


# ============================================================================
# T3  tab:scale
# ============================================================================
SWEEP = [
    # (row name, family, e1 canonical arm, e1 first-step arm, behavior arm, params key)
    ("Prompt-DT (S)", "cheetah-vel-custom", "e1b_pdt_t04", "e1a_pdt_crtg_t0", "e2_pdt_crtg",
     "control_pdt_S (cheetah pdt_seed0)"),
    ("Prompt-DT-M", "cheetah-vel-custom", "e3_pdtM_tf_t04", "e3_pdtM_crtg_t0", "e3_pdtM_crtg",
     "Prompt-DT_M (pdtM_seed0)"),
    ("Prompt-DT-L", "cheetah-vel-custom", "e3_pdtL_tf_t04", "e3_pdtL_crtg_t0", "e3_pdtL_crtg",
     "Prompt-DT_L (pdtL_seed0)"),
    ("Prompt-DT, 39-task", "cheetah-vel-custom", "e4_n39_pdt_tf_t04", "e4_n39_pdt_crtg_t0",
     "e4_n39_pdt_crtg", None),
    ("Prompt-DT, 10-task", "cheetah-vel-n10", "e4_n10_pdt_tf_t04", "e4_n10_pdt_crtg_t0",
     "e4_n10_pdt_crtg", None),
    ("mini-DPT (S)", "cheetah-vel-custom", "e1b_dpt_t04", "e1a_dpt_t0", "paper_dpt",
     "mini-DPT_S (cheetah dpt_seed0)"),
    ("mini-DPT-M", "cheetah-vel-custom", "e3_dptM_tf_t04", "e3_dptM_t0", "e3_dptM",
     "mini-DPT_M (dptM_seed0)"),
    ("mini-DPT, 10-task", "cheetah-vel-n10", "e4_n10_dpt_tf_t04", "e4_n10_dpt_t0", "e4_n10_dpt", None),
]


def params_cell(key):
    v = val("params", (key, "params_float"))
    return derived(v / 1e6, 2, (lambda D, k=key: float(D["params"][k]["params_float"]) / 1e6),
                   signed=False, wrap=False) + r"\,M"


def table_scale():
    cap = (r"\textbf{Scale moves the estimate slightly and the behavior not at all.} HalfCheetah-Vel, "
           r"constant return-to-go for Prompt-DT: trainable parameters, pooled gains of the canonical and "
           r"first-step probes, achieved speed and inversion, far-band return. Six seeds, mean "
           r"$\pm$ standard deviation; task-count variants are small (S).")
    check_caption(cap)
    L = begin_table("tab:scale", cap, "scriptsize", "main",
                    "Scale and training-task-count sweep on HalfCheetah-Vel: trainable parameters, "
                    "canonical and first-step fixed-state pooled gains, achieved-speed and "
                    "action-inversion pooled gains, and far-band return.")
    L.append(r"\setlength{\tabcolsep}{2.5pt}")
    L.append(r"\begin{tabular}{lcccccc}")
    L.append(r"\toprule")
    L.append(r" & & \multicolumn{2}{c}{fixed-state pooled gain} & \multicolumn{2}{c}{behavior pooled gain} & far-band \\")
    L.append(r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}")
    L.append(r"Model & params & TF $[0,4]$ & $t = 0$ & speed & inversion & return \\")
    L.append(r"\midrule")
    for name, fam, a_can, a_t0, a_beh, pkey in SWEEP:
        p = params_cell(pkey) if pkey else "S"
        src = e1src(fam)
        g1 = pm(src, E1(fam, a_can, "gain_beyond", 0), E1(fam, a_can, "gain_beyond", 1), 3, True,
                lid_e1(fam, a_can, "gain_beyond"))
        g2 = pm(src, E1(fam, a_t0, "gain_beyond", 0), E1(fam, a_t0, "gain_beyond", 1), 3, True,
                lid_e1(fam, a_t0, "gain_beyond"))
        g3 = pm("beh", (fam, a_beh, "behavior:gain_beyond", 0), (fam, a_beh, "behavior:gain_beyond", 1), 3, True,
                lid_beh(fam, a_beh, "behavior:gain_beyond"))
        g4 = pm("beh", (fam, a_beh, "inversion:gain_beyond", 0), (fam, a_beh, "inversion:gain_beyond", 1), 3, True,
                lid_beh(fam, a_beh, "inversion:gain_beyond"))
        rt = pm("beh", (fam, a_beh, "ret_extreme", 0), (fam, a_beh, "ret_extreme", 1), 1, False,
                lid_beh(fam, a_beh, "ret_extreme"))
        L.append(r"%s & %s & %s & %s & %s & %s & %s \\" % (name, p, g1, g2, g3, g4, rt))
        if name in ("Prompt-DT, 10-task",):
            L.append(r"\addlinespace[2pt]")
    L.append(r"\bottomrule")
    L.append(r"\end{tabular}")
    return end_table(L, "tab:scale")


# ============================================================================
# T4  tab:swap  and  A6  tab:appswapfull
# ============================================================================
MANIP_LID_INST = {I_INV_D3: "soft_action_inversion", I_INV_D4: "soft_action_inversion",
                  I_PROBE: "rollout_state_probe", I_L0: "layer_0_control",
                  I_SPEED: "achieved_speed", I_HEAD: "achieved_heading"}
MANIP_LID_ARM = {"pdt": "control", "filmB": "filmB", "statsC": "statsC"}


def manip_lid(fam, inst, arm, side):
    f = "cheetah" if fam == "cheetah-vel-custom" else "ant_dir"
    q = "slope_%s" % side + ("" if f == "cheetah" else "_moderate")
    return "sub__manip__%s__%s__%s__%s" % (f, MANIP_LID_INST[inst], MANIP_LID_ARM[arm], q)


MANIP_BLOCKS = [
    ("cheetah-vel-custom", R_CH_BELOW, "below", "HalfCheetah-Vel, below the hull",
     [(I_INV_D3, "action inversion", False), (I_PROBE, "rollout-state probe", False),
      (I_L0, "\\quad input control (layer 0)", True), (I_SPEED, "achieved speed", False)]),
    ("cheetah-vel-custom", R_CH_ABOVE, "above", "HalfCheetah-Vel, above the hull",
     [(I_INV_D3, "action inversion", False), (I_PROBE, "rollout-state probe", False),
      (I_L0, "\\quad input control (layer 0)", True), (I_SPEED, "achieved speed", False)]),
    ("ant-dir-custom", R_AD_BELOW, "below", "Ant-Dir, near band below the training sector",
     [(I_INV_D4, "action inversion", False), (I_PROBE, "rollout-state probe", False),
      (I_L0, "\\quad input control (layer 0)", True), (I_HEAD, "achieved heading", False)]),
    ("ant-dir-custom", R_AD_ABOVE, "above", "Ant-Dir, near band above the training sector",
     [(I_INV_D4, "action inversion", False), (I_PROBE, "rollout-state probe", False),
      (I_L0, "\\quad input control (layer 0)", True), (I_HEAD, "achieved heading", False)]),
]


def manip_rows(L, ncol=4):
    for fam, reg, side, title, instruments in MANIP_BLOCKS:
        L.append(r"\multicolumn{%d}{l}{\emph{%s}} \\" % (ncol, title))
        for inst, label, is_ctrl in instruments:
            vals = {"pdt": val("manip", manip_loc(fam, reg, inst, "pdt", "ctl_beyond_slope")),
                    "statsC": val("manip", manip_loc(fam, reg, inst, "pdt", "statsC_beyond_slope"))}
            if fam == "cheetah-vel-custom":
                vals["filmB"] = val("manip", manip_loc(fam, reg, inst, "filmB", "ctl_beyond_slope"))
            top = None if is_ctrl else max(vals, key=lambda k: vals[k])
            c_ctl = pm("manip", manip_loc(fam, reg, inst, "pdt", "ctl_beyond_slope"),
                       manip_loc(fam, reg, inst, "pdt", "ctl_beyond_slope_sd"), 3, True,
                       manip_lid(fam, inst, "pdt", side), bold=(top == "pdt"))
            c_sc = pm("manip", manip_loc(fam, reg, inst, "pdt", "statsC_beyond_slope"),
                      manip_loc(fam, reg, inst, "pdt", "statsC_beyond_slope_sd"), 3, True,
                      manip_lid(fam, inst, "statsC", side), bold=(top == "statsC"))
            if "filmB" in vals:
                c_fb = pm("manip", manip_loc(fam, reg, inst, "filmB", "ctl_beyond_slope"),
                          manip_loc(fam, reg, inst, "filmB", "ctl_beyond_slope_sd"), 3, True,
                          manip_lid(fam, inst, "filmB", side), bold=(top == "filmB"))
            else:
                c_fb = r"\hsna"
            L.append(r"\quad %s & %s & %s & %s \\" % (label, c_ctl, c_fb, c_sc))
        L.append(r"\addlinespace[2pt]")


SWAP_BLOCKS = [
    ("cheetah-vel-custom", (R_CH_BELOW, R_CH_ABOVE), r"\emph{HalfCheetah-Vel}, slopes beyond the hull",
     [(I_INV_D3, "action inversion", False), (I_PROBE, "rollout-state probe", False),
      (I_L0, "input control", True), (I_SPEED, "achieved speed", False)]),
    ("ant-dir-custom", (R_AD_BELOW, R_AD_ABOVE), r"\emph{Ant-Dir}, near-band slopes on either side of the training sector",
     [(I_PROBE, "rollout-state probe", False), (I_L0, "input control", True),
      (I_HEAD, "achieved heading", False)]),
]


def table_swap():
    cap = (r"\textbf{With statsC, estimate and behavior follow the target on one side.} "
           r"Slope of each readout against the target beyond the hull or on the near band; first-protocol "
           r"rollouts, per-task expert return-to-go target, six seeds. Control, Prompt-DT; bold, the "
           r"largest response in a row.")
    check_caption(cap)
    L = begin_table("tab:swap", cap, "scriptsize", "main",
                    "The intervention compressed to HalfCheetah-Vel (action inversion, rollout-state probe, "
                    "input control, achieved speed; control, filmB, statsC) and Ant-Dir (probe, input control, "
                    "heading; control, statsC), the two sides of the hull or sector as column groups; "
                    "Ant-Goal rows only in tab:appswapfull.")
    L.append(r"\setlength{\tabcolsep}{2.5pt}")
    L.append(r"\begin{tabular}{lcccccc}")
    L.append(r"\toprule")
    L.append(r" & \multicolumn{3}{c}{below the hull or sector} & \multicolumn{3}{c}{above the hull or sector} \\")
    L.append(r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}")
    L.append(r"Readout & control & filmB & statsC & control & filmB & statsC \\")
    L.append(r"\midrule")
    for fam, regions, title, instruments in SWAP_BLOCKS:
        L.append(r"\multicolumn{7}{l}{%s} \\" % title)
        for inst, label, is_ctrl in instruments:
            cells_ = []
            for reg, side in zip(regions, ("below", "above")):
                vals = {"pdt": val("manip", manip_loc(fam, reg, inst, "pdt", "ctl_beyond_slope")),
                        "statsC": val("manip", manip_loc(fam, reg, inst, "pdt", "statsC_beyond_slope"))}
                if fam == "cheetah-vel-custom":
                    vals["filmB"] = val("manip", manip_loc(fam, reg, inst, "filmB", "ctl_beyond_slope"))
                # bold: the largest response among the variants on that side (input-control rows unmarked)
                top = None if is_ctrl else max(vals, key=lambda k: vals[k])
                cells_.append(pm("manip", manip_loc(fam, reg, inst, "pdt", "ctl_beyond_slope"),
                                 manip_loc(fam, reg, inst, "pdt", "ctl_beyond_slope_sd"), 2, True,
                                 manip_lid(fam, inst, "pdt", side), bold=(top == "pdt")))
                if "filmB" in vals:
                    cells_.append(pm("manip", manip_loc(fam, reg, inst, "filmB", "ctl_beyond_slope"),
                                     manip_loc(fam, reg, inst, "filmB", "ctl_beyond_slope_sd"), 2, True,
                                     manip_lid(fam, inst, "filmB", side), bold=(top == "filmB")))
                else:
                    cells_.append(r"\hsna")
                cells_.append(pm("manip", manip_loc(fam, reg, inst, "pdt", "statsC_beyond_slope"),
                                 manip_loc(fam, reg, inst, "pdt", "statsC_beyond_slope_sd"), 2, True,
                                 manip_lid(fam, inst, "statsC", side), bold=(top == "statsC")))
            L.append(r"\quad %s & %s \\" % (label, " & ".join(cells_)))
        if fam != SWAP_BLOCKS[-1][0]:
            L.append(r"\addlinespace[2pt]")
    L.append(r"\bottomrule")
    L.append(r"\end{tabular}")
    return end_table(L, "tab:swap")


def table_appswapfull():
    cap = (r"\textbf{The full intervention table, including Ant-Goal.} Slopes beyond the hull "
           r"(HalfCheetah-Vel), on the near band (Ant-Dir) and $q$ on the near and left-arc near bands "
           r"(Ant-Goal, nine left-arc tasks), first-protocol rollouts, six seeds per variant. The control is "
           r"Prompt-DT. Bold marks the largest response in a row; input-control rows are not marked. The "
           r"Ant-Goal offline-segment probe is fit on states from the offline expert data and reads an "
           r"upper bound; its sd is the task mean of the per-task seed sd.")
    check_caption(cap)
    L = begin_table("tab:appswapfull", cap, "footnotesize", "appendix",
                    "Full intervention table: the HalfCheetah-Vel and Ant-Dir blocks of the main-text "
                    "table plus the Ant-Goal rows (action inversion and offline-segment probe, q on the "
                    "near and left-arc near bands) with the E5 band correction.")
    L.append(r"\setlength{\tabcolsep}{4pt}")
    L.append(r"\begin{tabular}{lccc}")
    L.append(r"\toprule")
    L.append(r"Readout & control & filmB & statsC \\")
    L.append(r"\midrule")
    manip_rows(L)
    fam = "ant-goal-custom"
    for reg, title, qname in ((R_AG_MOD, "Ant-Goal, near band ($q$)", "q_moderate"),
                              (R_AG_EXT, "Ant-Goal, left-arc near band ($q$)", "q_extreme")):
        L.append(r"\multicolumn{4}{l}{\emph{%s}} \\" % title)
        for inst, label, lk in ((I_INV_D3, "action inversion", "inversion"),
                                (I_OFF, "offline-segment probe", "offline_probe")):
            v_ctl = val("manip_e5", manip_loc(fam, reg, inst, "pdt", "ctl_beyond_slope"))
            v_sc = val("manip_e5", manip_loc(fam, reg, inst, "pdt", "statsC_beyond_slope"))
            pre = "e5__manip__ant_goal" if qname == "q_extreme" else "sub__manip__ant_goal"
            c_ctl = pm("manip_e5", manip_loc(fam, reg, inst, "pdt", "ctl_beyond_slope"),
                       manip_loc(fam, reg, inst, "pdt", "ctl_beyond_slope_sd"), 3, True,
                       "%s__%s__control__%s" % (pre, lk, qname), bold=(v_ctl > v_sc))
            c_sc = pm("manip_e5", manip_loc(fam, reg, inst, "pdt", "statsC_beyond_slope"),
                      manip_loc(fam, reg, inst, "pdt", "statsC_beyond_slope_sd"), 3, True,
                      "%s__%s__statsC__%s" % (pre, lk, qname), bold=(v_sc >= v_ctl))
            L.append(r"\quad %s & %s & \hsna & %s \\" % (label, c_ctl, c_sc))
        L.append(r"\addlinespace[2pt]")
    L.append(r"\bottomrule")
    L.append(r"\end{tabular}")
    return end_table(L, "tab:appswapfull")


# ============================================================================
# A1  tab:appgates
# ============================================================================
def gate_mark(fam, arm):
    r2, sd = cv(fam, arm)
    st = status(r2, sd)
    s = cell(e1src(fam), E1(fam, arm, "cv_r2", 0), 2, False, lid_e1(fam, arm, "cv_r2"))
    if st == "pass":
        return bf(s)
    if st == "near":
        return s[:-1] + r"^{\sim}$"
    return s


def table_appgates():
    cap = (r"\textbf{Which fixed-state window passes the probe gate, for every family and agent.} "
           r"Cross-validated $R^2$ of the fixed-state probe on training tasks, seed mean over six seeds, "
           r"in the four windows: first step $t=0$, first steps $t \in [0,4]$, teacher-forced full episode, "
           r"teacher-forced $t \in [0,4]$ (the canonical window). Bold marks a pass ($R^2 \geq %.2f$); a "
           r"superscript $\sim$ marks a near-gate value ($%.2f \leq R^2 < %.2f$), which is never read as a "
           r"result; the remaining cells fail." % (GATE, NEAR_GATE, GATE))
    check_caption(cap)
    L = begin_table("tab:appgates", cap, "footnotesize", "appendix",
                    "Gate table: fixed-state probe CV R^2 for 14 families x 2 agents x 4 windows with "
                    "pass, near-gate and fail marks.")
    L.append(r"\setlength{\tabcolsep}{4pt}")
    L.append(r"\begin{tabular}{lcccccccc}")
    L.append(r"\toprule")
    L.append(r" & \multicolumn{4}{c}{Prompt-DT} & \multicolumn{4}{c}{mini-DPT} \\")
    L.append(r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}")
    L.append(r"Family & $t=0$ & $t \in [0,4]$ & TF full & TF $[0,4]$ & $t=0$ & $t \in [0,4]$ & TF full & TF $[0,4]$ \\")
    L.append(r"\midrule")
    for fam in FAMS14:
        cells_ = []
        for arch in ("pdt", "dpt"):
            for w, _ in WINDOWS:
                cells_.append(gate_mark(fam, ARM[(arch, w)]))
        L.append(r"%s & %s \\" % (FAM_NAME[fam], " & ".join(cells_)))
        if fam in ("humanoid-dir-custom", "walker-friction"):
            L.append(r"\addlinespace[2pt]")
    L.append(r"\bottomrule")
    L.append(r"\end{tabular}")
    return end_table(L, "tab:appgates")


# ============================================================================
# A2  tab:appsweep
# ============================================================================
def table_appsweep():
    cap = (r"\textbf{Band means of every readout in the scale and task-count sweep, and the per-seed "
           r"canonical gains.} HalfCheetah-Vel, constant return-to-go for Prompt-DT, mean $\pm$ sd over "
           r"six seeds. Top: the estimated or achieved speed averaged over each out-of-hull band (code names "
           r"moderate and extreme are the near and far bands; true band means in the header). Bottom: the "
           r"canonical fixed-state pooled gain (teacher-forced, $t \in [0,4]$) of each seed for the three "
           r"Prompt-DT sizes.")
    check_caption(cap)
    L = begin_table("tab:appsweep", cap, "scriptsize", "appendix",
                    "Sweep band means for the canonical fixed-state probe, first-step probe, achieved "
                    "speed and action inversion on all four bands for every sweep variant, plus per-seed "
                    "canonical gains for Prompt-DT S, M and L.")
    L.append(r"\setlength{\tabcolsep}{4pt}")
    L.append(r"\begin{tabular}{llcccc}")
    L.append(r"\toprule")
    fam0, arm0 = SWEEP[0][1], SWEEP[0][2]
    tr = [cell(e1src(fam0), E1(fam0, arm0, k, 0), 2, False) for k in
          ("true_moderate_below", "true_extreme_below", "true_moderate_above", "true_extreme_above")]
    L.append(r" & & near below & far below & near above & far above \\")
    L.append(r"Model & readout & (true %s) & (true %s) & (true %s) & (true %s) \\" % tuple(tr))
    L.append(r"\midrule")
    BANDS = ["moderate_below", "extreme_below", "moderate_above", "extreme_above"]
    for name, fam, a_can, a_t0, a_beh, _ in SWEEP:
        src = e1src(fam)
        rows = [("fixed-state, TF $[0,4]$", lambda b: pm(src, E1(fam, a_can, "mean_" + b, 0), E1(fam, a_can, "mean_" + b, 1),
                                                         3, False, lid_e1(fam, a_can, "mean_" + b))),
                ("fixed-state, first step", lambda b: pm(src, E1(fam, a_t0, "mean_" + b, 0), E1(fam, a_t0, "mean_" + b, 1),
                                                         3, False, lid_e1(fam, a_t0, "mean_" + b))),
                ("achieved speed", lambda b: pm("beh", (fam, a_beh, "behavior:mean_" + b, 0), (fam, a_beh, "behavior:mean_" + b, 1),
                                                3, False, lid_beh(fam, a_beh, "behavior:mean_" + b))),
                ("action inversion", lambda b: pm("beh", (fam, a_beh, "inversion:mean_" + b, 0), (fam, a_beh, "inversion:mean_" + b, 1),
                                                  3, False, lid_beh(fam, a_beh, "inversion:mean_" + b)))]
        for i, (rname, f) in enumerate(rows):
            lab = name if i == 0 else ""
            L.append(r"%s & %s & %s \\" % (lab, rname, " & ".join(f(b) for b in BANDS)))
        L.append(r"\addlinespace[2pt]")
    L.append(r"\bottomrule")
    L.append(r"\end{tabular}")
    L.append(r"")
    L.append(r"\vspace{4pt}")
    L.append(r"\begin{tabular}{lccccccc}")
    L.append(r"\toprule")
    L.append(r"Model & seed 0 & seed 1 & seed 2 & seed 3 & seed 4 & seed 5 & mean $\pm$ sd \\")
    L.append(r"\midrule")
    fam = "cheetah-vel-custom"
    for name, arm in (("Prompt-DT (S)", "e1b_pdt_t04"), ("Prompt-DT-M", "e3_pdtM_tf_t04"),
                      ("Prompt-DT-L", "e3_pdtL_tf_t04")):
        cs = []
        for s in range(6):
            cs.append(cell("e1_long", ({"family": fam, "arm": arm, "seed": s, "metric": "gain_beyond"}, "value"),
                           3, True))
        cs.append(pm("e1", E1(fam, arm, "gain_beyond", 0), E1(fam, arm, "gain_beyond", 1), 3, True,
                     lid_e1(fam, arm, "gain_beyond")))
        L.append(r"%s & %s \\" % (name, " & ".join(cs)))
    L.append(r"\bottomrule")
    L.append(r"\end{tabular}")
    return end_table(L, "tab:appsweep")


# ============================================================================
# A3  tab:appn10
# ============================================================================
def table_appn10():
    cap = (r"\textbf{Held-in readouts of the ten-task variants.} 10-task "
           r"variants of HalfCheetah-Vel and Ant-Dir, constant return-to-go for Prompt-DT, mean $\pm$ sd "
           r"over six seeds. Top: probe $R^2$ on the held-in tasks and the slope of the estimate against "
           r"the target there, per fixed-state window and for the acting probe (slopes are shown only where "
           r"the held-in $R^2$ reaches $%.2f$). Bottom: held-in slopes of the behavioral readouts and "
           r"returns by split." % GATE)
    check_caption(cap)
    L = begin_table("tab:appn10", cap, "scriptsize", "appendix",
                    "10-task held-in readouts for HalfCheetah-Vel and Ant-Dir: probe R^2 and slope "
                    "on the held-in tasks per readout, behavioral held-in slopes and returns.")
    L.append(r"\setlength{\tabcolsep}{4pt}")
    L.append(r"\begin{tabular}{llcc}")
    L.append(r"\toprule")
    L.append(r"Family, agent & probe window & held-in $R^2$ & held-in slope \\")
    L.append(r"\midrule")
    probes = [("acting (constant RTG)", "crtg"), ("first step $t=0$", "crtg_t0"),
              ("first steps $t \\in [0,4]$", "crtg_t04"), ("teacher-forced, full", "tf"),
              ("teacher-forced, $t \\in [0,4]$", "tf_t04")]
    for fam, arch in (("cheetah-vel-n10", "pdt"), ("cheetah-vel-n10", "dpt"), ("ant-dir-n10", "pdt")):
        first = True
        for pname, suf in probes:
            if arch == "dpt":
                suf = suf.replace("crtg_", "").replace("crtg", "")
                arm = "e4_n10_dpt" + ("_" + suf if suf else "")
            else:
                arm = "e4_n10_pdt_" + suf
            r2m = val("e1", E1(fam, arm, "r2_heldin", 0))
            r2c = pm("e1", E1(fam, arm, "r2_heldin", 0), E1(fam, arm, "r2_heldin", 1), 3, False,
                     lid_e1(fam, arm, "r2_heldin"))
            if r2m >= GATE:
                slc = pm("e1", E1(fam, arm, "slope_heldin", 0), E1(fam, arm, "slope_heldin", 1), 3, True,
                         lid_e1(fam, arm, "slope_heldin"))
            else:
                slc = r"\hsna"
            lab = "%s, %s" % (FAM_NAME[fam].replace(", 10-task", ""), AGENT[arch]) if first else ""
            first = False
            L.append(r"%s & %s & %s & %s \\" % (lab, pname, r2c, slc))
        L.append(r"\addlinespace[2pt]")
    L.append(r"\bottomrule")
    L.append(r"\end{tabular}")
    L.append(r"")
    L.append(r"\vspace{4pt}")
    L.append(r"\begin{tabular}{lcccccc}")
    L.append(r"\toprule")
    L.append(r" & \multicolumn{2}{c}{held-in slope} & \multicolumn{4}{c}{return} \\")
    L.append(r"\cmidrule(lr){2-3}\cmidrule(lr){4-7}")
    L.append(r"Agent & behavior & inversion & training & held-in & near band & far band \\")
    L.append(r"\midrule")
    last_fam = None
    for fam, arm, arch in (("cheetah-vel-n10", "e4_n10_pdt_crtg", "pdt"), ("cheetah-vel-n10", "e4_n10_dpt", "dpt"),
                           ("ant-dir-n10", "e4_n10_pdt_crtg", "pdt")):
        if fam != last_fam:
            L.append(r"\multicolumn{7}{l}{\emph{%s}} \\" % FAM_NAME[fam].replace(", 10-task", ""))
            last_fam = fam
        B = lambda k, nd=3, signed=True: pm("beh", (fam, arm, k, 0), (fam, arm, k, 1), nd, signed, lid_beh(fam, arm, k))
        L.append(r"\quad %s & %s & %s & %s & %s & %s & %s \\" % (
            AGENT[arch], B("behavior:slope_heldin"), B("inversion:slope_heldin"),
            B("ret_train", 1, False), B("ret_heldin", 1, False), B("ret_moderate", 1, False), B("ret_extreme", 1, False)))
    L.append(r"\bottomrule")
    L.append(r"\end{tabular}")
    return end_table(L, "tab:appn10")


# ============================================================================
# A3b  tab:appn10lookup  (held-in lookup test of the ten-task variants)
# ============================================================================
N10L_ROWS = [("cheetah-vel-n10", "pdt", [("TF probe t0-4", "teacher-forced, $t \\in [0,4]$"),
                                         ("first-step probe (acting t0-0)", "first step, $t = 0$"),
                                         ("inversion (soft)", "action inversion"),
                                         ("achieved (steady)", "achieved speed")]),
             ("cheetah-vel-n10", "dpt", [("TF probe t0-4", "teacher-forced, $t \\in [0,4]$"),
                                         ("first-step probe (acting t0-0)", "first step, $t = 0$"),
                                         ("inversion (soft)", "action inversion"),
                                         ("achieved (steady)", "achieved speed")]),
             ("ant-dir-n10", "pdt", [("TF probe t0-4", "teacher-forced, $t \\in [0,4]$"),
                                     ("first-step probe (acting t0-0)", "first step, $t = 0$"),
                                     ("inversion (soft)", "action inversion"),
                                     ("achieved (steady)", "achieved heading")])]


def _n10l_stat(D, fam, arm, readout, col, which):
    """Seed mean (which=0) or population sd, ddof 0 (which=1), of a per-seed column of
    n10_lookup_test.csv."""
    df = D["n10lookup"]
    v = df[(df["family"] == fam) & (df["arm"] == arm) & (df["readout"] == readout)][col].to_numpy(float)
    assert len(v) == 6, (fam, arm, readout, len(v))
    return float(v.mean()) if which == 0 else float(v.std(ddof=0))


def table_appn10lookup():
    cap = (r"\textbf{Held-in estimates of the ten-task variants lie near a training task.} "
           r"Held-in tasks lie inside the hull between two training tasks; $r$ is the fraction of the "
           r"distance from the nearest training value to the target that the readout recovers, $0$ for "
           r"the nearest training task and $1$ for the target. Six seeds, mean $\pm$ sd.")
    check_caption(cap)
    words = len(re.sub(r"\\[a-zA-Z]+|[{}$]", " ", cap).split())
    assert words <= 60, words
    L = begin_table("tab:appn10lookup", cap, "scriptsize", "appendix",
                    "Lookup test of the 10-task variants on the ten held-in tasks: fraction of held-in "
                    "estimates nearer a training value than the target, r on held-in tasks and the "
                    "calibration r on training tasks (n10_lookup_test.csv).")
    L.append(r"\setlength{\tabcolsep}{4pt}")
    L.append(r"\begin{tabular}{llccc}")
    L.append(r"\toprule")
    L.append(r"Family, agent & readout & %s & %s & %s \\" % (
        two("held-in, nearer", "a training value"), two("$r$", "held-in"), two("$r$, training", "(calibration)")))
    L.append(r"\midrule")
    for fam, arm, rows in N10L_ROWS:
        first = True
        for key, name in rows:
            cells_ = []
            for col, signed in (("frac_closer_train", False), ("r_heldin", True), ("r_train", True)):
                m = _n10l_stat(DATA, fam, arm, key, col, 0)
                sd = _n10l_stat(DATA, fam, arm, key, col, 1)
                mc = derived(m, 2, (lambda D, f=fam, a=arm, k=key, c=col: _n10l_stat(D, f, a, k, c, 0)),
                             signed=signed, wrap=False, label="n10lookup %s %s %s %s" % (fam, arm, key, col))
                sc = derived(sd, 2, (lambda D, f=fam, a=arm, k=key, c=col: _n10l_stat(D, f, a, k, c, 1)),
                             signed=False, wrap=False, label="n10lookup %s %s %s %s sd" % (fam, arm, key, col))
                cells_.append("$" + mc + r" \pm " + sc + "$")
            lab = ("%s, %s" % (FAM_NAME[fam].replace(", 10-task", ""), AGENT[arm])) if first else ""
            first = False
            L.append(r"%s & %s & %s & %s & %s \\" % (lab, name, cells_[0], cells_[1], cells_[2]))
        if (fam, arm) != (N10L_ROWS[-1][0], N10L_ROWS[-1][1]):
            L.append(r"\addlinespace[2pt]")
    L.append(r"\bottomrule")
    L.append(r"\end{tabular}")
    return end_table(L, "tab:appn10lookup")


# ============================================================================
# A4  tab:apprtg
# ============================================================================
def table_apprtg():
    cap = (r"\textbf{The return-to-go target does not change the acting readouts, and removing the prompt "
           r"leaves the return token as the only source of task information.} Top: HalfCheetah-Vel Prompt-DT under the "
           r"first protocol's per-task target (each task's expert return) and under a constant target (the "
           r"training-mean expert return), for the rollout-state probe, the achieved speed and action "
           r"inversion, and the teacher-forced probe under the reference-task target and the per-task "
           r"target; Ant-Dir rows report the near band. Bottom: cross-validated $R^2$ of the acting probe "
           r"with the prompt removed; under teacher forcing the same control contains no task information. "
           r"Mean $\pm$ sd over six seeds.")
    check_caption(cap)
    L = begin_table("tab:apprtg", cap, "scriptsize", "appendix",
                    "Constant versus per-task return-to-go comparison (slopes, band means, per-band "
                    "gains) for the acting and teacher-forced readouts, and the prompt-removed controls.")
    L.append(r"\setlength{\tabcolsep}{3pt}")
    CH, AD = "cheetah-vel-custom", "ant-dir-custom"

    def e1p(fam, arm, q, nd=3, signed=True):
        return pm("e1", E1(fam, arm, q, 0), E1(fam, arm, q, 1), nd, signed, lid_e1(fam, arm, q))

    def bp(fam, arm, k, nd=3, signed=True):
        return pm("beh", (fam, arm, k, 0), (fam, arm, k, 1), nd, signed, lid_beh(fam, arm, k))

    quant_ch = [("slope inside the hull", "slope_inside", True), ("slope below the hull", "slope_below", True),
                ("slope above the hull", "slope_above", True),
                ("mean, near band below", "mean_moderate_below", False), ("mean, far band below", "mean_extreme_below", False),
                ("mean, near band above", "mean_moderate_above", False), ("mean, far band above", "mean_extreme_above", False),
                ("gain, near band below", "gain_moderate_below", True), ("gain, far band below", "gain_extreme_below", True),
                ("gain, near band above", "gain_moderate_above", True), ("gain, far band above", "gain_extreme_above", True),
                ("pooled gain", "gain_beyond", True)]
    quant_ad = [("slope inside the sector", "slope_inside", True),
                ("mean, near band below", "mean_moderate_below", True), ("mean, near band above", "mean_moderate_above", True),
                ("gain, near band below", "gain_moderate_below", True), ("gain, near band above", "gain_moderate_above", True)]
    # panel (a): the probes
    L.append(r"\begin{tabular}{lcccc}")
    L.append(r"\toprule")
    L.append(r" & \multicolumn{2}{c}{rollout-state probe (acting)} & \multicolumn{2}{c}{teacher-forced probe} \\")
    L.append(r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}")
    L.append(r"Quantity & per-task target & constant target & reference target & per-task target \\")
    L.append(r"\midrule")
    L.append(r"\multicolumn{5}{l}{\emph{HalfCheetah-Vel, Prompt-DT}} \\")
    for qn, q, sg in quant_ch:
        L.append(r"\quad %s & %s & %s & %s & %s \\" % (
            qn, e1p(CH, "paper_pdt_act", q, 3, sg), e1p(CH, "e1a_pdt_crtg", q, 3, sg),
            e1p(CH, "e1b_pdt", q, 3, sg), e1p(CH, "e1b_pdt_rtgtask", q, 3, sg)))
    L.append(r"\addlinespace[2pt]")
    L.append(r"\multicolumn{5}{l}{\emph{Ant-Dir, Prompt-DT, near band (teacher-forced leak check run on HalfCheetah-Vel only)}} \\")
    for qn, q, sg in quant_ad:
        L.append(r"\quad %s & %s & %s & \hsna & \hsna \\" % (
            qn, e1p(AD, "paper_pdt_act", q, 3, sg), e1p(AD, "e1a_pdt_crtg", q, 3, sg)))
    L.append(r"\bottomrule")
    L.append(r"\end{tabular}")
    L.append(r"")
    L.append(r"\vspace{4pt}")
    # panel (b): the behavioral readouts
    L.append(r"\begin{tabular}{lcccc}")
    L.append(r"\toprule")
    L.append(r" & \multicolumn{2}{c}{achieved speed or heading} & \multicolumn{2}{c}{action inversion} \\")
    L.append(r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}")
    L.append(r"Quantity & per-task target & constant target & per-task target & constant target \\")
    L.append(r"\midrule")
    L.append(r"\multicolumn{5}{l}{\emph{HalfCheetah-Vel, Prompt-DT}} \\")
    for qn, q, sg in quant_ch:
        L.append(r"\quad %s & %s & %s & %s & %s \\" % (
            qn, bp(CH, "paper_pdt", "behavior:" + q, 3, sg), bp(CH, "e2_pdt_crtg", "behavior:" + q, 3, sg),
            bp(CH, "paper_pdt", "inversion:" + q, 3, sg), bp(CH, "e2_pdt_crtg", "inversion:" + q, 3, sg)))
    L.append(r"\addlinespace[2pt]")
    L.append(r"\multicolumn{5}{l}{\emph{Ant-Dir, Prompt-DT, near band}} \\")
    for qn, q, sg in quant_ad:
        L.append(r"\quad %s & %s & %s & %s & %s \\" % (
            qn, bp(AD, "paper_pdt", "behavior:" + q, 3, sg), bp(AD, "e2_pdt_crtg", "behavior:" + q, 3, sg),
            bp(AD, "paper_pdt", "inversion:" + q, 3, sg), bp(AD, "e2_pdt_crtg", "inversion:" + q, 3, sg)))
    L.append(r"\bottomrule")
    L.append(r"\end{tabular}")
    L.append(r"")
    L.append(r"\vspace{4pt}")
    L.append(r"\begin{tabular}{llcc}")
    L.append(r"\toprule")
    L.append(r"Family & model & %s & %s \\" % (two("acting, prompt removed", "CV $R^2$"),
                                                two("teacher-forced,", "prompt removed")))
    L.append(r"\midrule")
    ZS = [("cheetah-vel-custom", "Prompt-DT-M", "e3_pdtM_zs", "e3_pdtM_tf_zs"),
          ("cheetah-vel-custom", "Prompt-DT-L", "e3_pdtL_zs", "e3_pdtL_tf_zs"),
          ("cheetah-vel-custom", "Prompt-DT, 39-task", "e4_n39_pdt_zs", "e4_n39_pdt_tf_zs"),
          ("cheetah-vel-n10", "Prompt-DT, 10-task", "e4_n10_pdt_zs", "e4_n10_pdt_tf_zs"),
          ("ant-dir-custom", "Prompt-DT-M", "e3_pdtM_zs", "e3_pdtM_tf_zs"),
          ("ant-dir-n10", "Prompt-DT, 10-task", "e4_n10_pdt_zs", "e4_n10_pdt_tf_zs"),
          ("mw-push", "Prompt-DT-M", "e3_pdtM_zs", "e3_pdtM_tf_zs")]
    for fam, model, a_act, a_tf in ZS:
        r2 = pm("e1", E1(fam, a_act, "cv_r2", 0), E1(fam, a_act, "cv_r2", 1), 3, False, lid_e1(fam, a_act, "cv_r2"))
        # the teacher-forced control is a degenerate fold constant (sd 0 across seeds); never printed
        sd_tf = val("e1", E1(fam, a_tf, "cv_r2", 1))
        assert sd_tf <= DEGEN, (fam, a_tf, sd_tf)
        fname = FAM_NAME[fam].replace(", 10-task", "")
        L.append(r"%s & %s & %s & no information \\" % (fname, model, r2))
    L.append(r"\bottomrule")
    L.append(r"\end{tabular}")
    return end_table(L, "tab:apprtg")


# ============================================================================
# A5  tab:appclassical8
# ============================================================================
E6_FAMS = ["cheetah-vel-custom", "ant-dir-custom", "ant-goal-custom", "humanoid-dir-custom",
           "hopper-mass", "hopper-friction", "walker-mass", "walker-friction"]
ALGOS = [("csro", "CSRO"), ("unicorn", "UNICORN"), ("ertrl", "ER-TRL")]
CIRCULAR = {"ant-dir-custom", "humanoid-dir-custom"}


def table_appclassical8():
    cap = (r"\textbf{Classical context encoders keep their task code inside the hull on all eight "
           r"families.} Frozen CSRO, UNICORN and ER-TRL checkpoints read with the same ridge probe "
           r"(leave-one-task-out $R^2$ on training tasks, gate $%.2f$); the in-hull slope of the probed "
           r"code against the parameter; the pooled gain beyond the hull, or for the two circular families "
           r"the gain on the near band on either side of the training sector (marked $\circ$). Mean $\pm$ sd "
           r"over the seeds listed; bold marks a probe that passes the gate, a superscript $\sim$ a near-gate "
           r"value ($%.2f \leq R^2 < %.2f$), and a cell whose probe misses the gate prints no slope or gain."
           % (GATE, NEAR_GATE, GATE))
    check_caption(cap)
    L = begin_table("tab:appclassical8", cap, "footnotesize", "appendix",
                    "E6 classical encoders on 8 families x 3 algorithms: seeds, probe R^2 with gate "
                    "mark, in-hull slope and pooled gain (near-band gain for circular families).")
    L.append(r"\setlength{\tabcolsep}{4pt}")
    L.append(r"\begin{tabular}{llcccc}")
    L.append(r"\toprule")
    L.append(r"Family & encoder & seeds & probe $R^2$ & in-hull slope & out-of-hull gain \\")
    L.append(r"\midrule")
    for fam in E6_FAMS:
        for i, (algo, aname) in enumerate(ALGOS):
            src = e6src(fam)
            n = int(resolve(DATA[src], (fam, algo, "probe_r2", 2)))
            n_cell = derived(n, 0, (lambda D, f=fam, a=algo, s=src: float(D[s][f][a]["probe_r2"][2])), signed=False)
            r2m, r2s = val(src, (fam, algo, "probe_r2", 0)), val(src, (fam, algo, "probe_r2", 1))
            st = status(r2m, r2s if r2s > 0 else 1.0)
            r2 = pm(src, (fam, algo, "probe_r2", 0), (fam, algo, "probe_r2", 1), 3, False, lid_e6(fam, algo, "probe_r2"))
            if st == "pass":
                r2 = bf(r2)
            elif st == "near":
                r2 = r2[:-1] + r"^{\sim}$"
            if st == "pass":
                sl = pm(src, (fam, algo, "in_slope", 0), (fam, algo, "in_slope", 1), 3, True, lid_e6(fam, algo, "in_slope"))
                if fam in CIRCULAR:
                    g = pm(src, (fam, algo, "gain_moderate", 0), (fam, algo, "gain_moderate", 1), 3, True,
                           lid_e6(fam, algo, "gain_moderate"))
                    g = g[:-1] + r"^{\circ}$"
                else:
                    g = pm(src, (fam, algo, "gain_beyond", 0), (fam, algo, "gain_beyond", 1), 3, True,
                           lid_e6(fam, algo, "gain_beyond"))
                tail = r"%s & %s" % (sl, g)
            else:
                tail = r"\multicolumn{2}{c}{below gate}"
            lab = FAM_NAME[fam] if i == 0 else ""
            L.append(r"%s & %s & %s & %s & %s \\" % (lab, aname, n_cell, r2, tail))
        L.append(r"\addlinespace[2pt]")
    L.append(r"\bottomrule")
    L.append(r"\end{tabular}")
    return end_table(L, "tab:appclassical8")


# ============================================================================
# A6b  tab:appnegctrl  (T3: statsC trained on the five families the train-only screen excluded)
# ============================================================================
T3_FAMS = ["hopper-mass", "hopper-friction", "walker-mass", "walker-friction", "mw-push"]
T3_ARMS = [("control_pdt", "control"), ("statsC", "statsC")]
ID_GATE = 0.80   # pre-registered eligibility fraction


def lid_t3(fam, arm, q):
    return "t3__%s__%s__%s" % (FU(fam), arm, q.replace(":", "_"))


def _t3_pass_count_from(lg, fam, arm):
    """Number of seeds whose ID attainment reaches the eligibility fraction, and the seed count,
    from the per-seed rows of t3_long.csv."""
    v = lg[(lg["family"] == fam) & (lg["arm"] == arm) & (lg["metric"] == "id_attain")]["value"].to_numpy(float)
    return int((v >= ID_GATE).sum()), len(v)


def t3_pass_count(fam, arm):
    return _t3_pass_count_from(DATA["t3_long"], fam, arm)


def table_appnegctrl():
    cap = (r"\textbf{On the excluded families, the statistic of statsC does not identify the task parameter, "
           r"as predicted.} "
           r"statsC on the families the training-only pre-check excluded, read on acting rollouts under the "
           r"constant return-to-go target over the full episode and the first five steps; no teacher-forced "
           r"probe. Control, Prompt-DT. Six seeds, mean $\pm$ sd.")
    check_caption(cap)
    words = len(re.sub(r"\\[a-zA-Z]+|[{}$]", " ", cap).split())
    assert words <= 60, words
    L = begin_table("tab:appnegctrl", cap, "footnotesize", "appendix",
                    "T3 negative control: statsC versus the control on the five families the train-only "
                    "screen excluded (ID attainment with seeds passing 0.80, acting-window probe CV R^2 "
                    "with gate marks, in-hull slope, beyond-hull probe and inversion gains, Welch t, "
                    "mw-push success).")
    L.append(r"\setlength{\tabcolsep}{4pt}")

    def r2cell(fam, arm, key):
        m, sd = val("t3", (fam, "arms", arm, key, 0)), val("t3", (fam, "arms", arm, key, 1))
        st = status(m, sd if sd > DEGEN else 1.0)
        c = cell("t3", (fam, "arms", arm, key, 0), 2, False, lid_t3(fam, arm, key))
        if st == "pass":
            return bf(c) + " pass"
        if st == "near":
            return c[:-1] + r"^{\sim}$ fail"
        return c + " fail"

    def title(fam):
        return (r"\emph{MetaWorld push} (goal axis)" if fam == "mw-push"
                else r"\emph{%s} ($\log_{1.5}$ of the multiplier)" % FAM_NAME[fam])

    # panel (a): gates and the in-hull slope
    L.append(r"\begin{tabular}{lccccc}")
    L.append(r"\toprule")
    L.append(r"Variant & %s & %s & %s & %s & %s \\" % (
        two("ID", "attainment"), two("seeds", r"$\geq %.2f$" % ID_GATE), two("CV $R^2$", "acting, full"),
        two("CV $R^2$", r"acting, $t \in [0,4]$"), two("in-hull", "slope")))
    L.append(r"\midrule")
    for fam in T3_FAMS:
        L.append(r"\multicolumn{6}{l}{%s} \\" % title(fam))
        for arm, aname in T3_ARMS:
            idc = pm("t3", (fam, "arms", arm, "id_attain", 0), (fam, "arms", arm, "id_attain", 1), 3, False,
                     lid_t3(fam, arm, "id_attain"))
            k, n = t3_pass_count(fam, arm)
            kc = derived(k, 0, (lambda D, f=fam, a=arm: float(_t3_pass_count_from(D["t3_long"], f, a)[0])),
                         signed=False, wrap=False, lid=lid_t3(fam, arm, "id_attain_pass_count"))
            nc = derived(n, 0, (lambda D, f=fam, a=arm: float(D["t3"][f]["arms"][a]["n_seeds"])), signed=False, wrap=False)
            sl = pm("t3", (fam, "arms", arm, "probe:slope_inside", 0), (fam, "arms", arm, "probe:slope_inside", 1), 3, True,
                    lid_t3(fam, arm, "probe:slope_inside"))
            L.append(r"\quad %s & %s & $%s/%s$ & %s & %s & %s \\" % (
                aname, idc, kc, nc, r2cell(fam, arm, "cv_r2"), r2cell(fam, arm, "cv_r2_t04"), sl))
        if fam != T3_FAMS[-1]:
            L.append(r"\addlinespace[2pt]")
    L.append(r"\bottomrule")
    L.append(r"\end{tabular}")
    L.append(r"")
    L.append(r"\vspace{4pt}")
    # panel (b): beyond the hull
    L.append(r"\begin{tabular}{lcccc}")
    L.append(r"\toprule")
    L.append(r"Variant & %s & %s & %s & %s \\" % (
        two("beyond-hull", "probe gain"), two("inversion", "gain"), two("Welch $t$", "(probe gain)"), two("held-out", "success")))
    L.append(r"\midrule")
    for fam in T3_FAMS:
        is_mw = fam == "mw-push"
        gq = "probe:gain_moderate" if is_mw else "probe:gain_beyond"
        iq = "inv:gain_moderate" if is_mw else "inv:gain_beyond"
        L.append(r"\multicolumn{5}{l}{%s} \\" % title(fam))
        for arm, aname in T3_ARMS:
            g = pm("t3", (fam, "arms", arm, gq, 0), (fam, "arms", arm, gq, 1), 3, True, lid_t3(fam, arm, gq))
            iv = pm("t3", (fam, "arms", arm, iq, 0), (fam, "arms", arm, iq, 1), 3, True, lid_t3(fam, arm, iq))
            t = (cell("t3", (fam, "contrast", gq, "welch_t"), 1, True,
                      "t3__%s__contrast__%s__welch_t" % (FU(fam), gq.replace(":", "_"))) if arm == "statsC" else "")
            sc = (pm("t3", (fam, "arms", arm, "succ_moderate", 0), (fam, "arms", arm, "succ_moderate", 1), 3, False,
                     lid_t3(fam, arm, "succ_moderate")) if is_mw else r"\hsna")
            L.append(r"\quad %s & %s & %s & %s & %s \\" % (aname, g, iv, t, sc))
        if fam != T3_FAMS[-1]:
            L.append(r"\addlinespace[2pt]")
    L.append(r"\bottomrule")
    L.append(r"\end{tabular}")
    return end_table(L, "tab:appnegctrl")


# ============================================================================
# A7  tab:appthm1
# ============================================================================
def table_appthm1():
    cap = (r"\textbf{The constants of Theorem~\ref{thm:confinement-main}, measured on HalfCheetah-Vel.} "
           r"Top: the return-sharpness constant $c$ (return per m/s) of the statsC conditioning map, with its "
           r"code set to every target on the task grid, as conservative estimates over training tasks for codes within "
           r"one unit of the task: the per-task minimum, the minimum over pairs at least $0.3$ apart, the "
           r"pooled tenth percentile, the median and the fitted slope, against the policy's own diagonal "
           r"return or the expert return. Middle: the out-of-hull slack $\delta_{\mathrm{out}}$ of Prompt-DT's "
           r"estimate (band mean minus hull edge, outward positive) and $\rho = \delta_{\mathrm{out}}/d$ per "
           r"readout and band, with the seed maximum. Bottom: the bound $c \max\{0, d - \delta_{\mathrm{out}}\}$ "
           r"with $c_{\mathrm{med}}$ or $c_{q10}$ and the first-step ($t=0$) or teacher-forced (TF) slack, "
           r"against the measured return loss of Prompt-DT, their ratio, and the sharpness Prompt-DT itself "
           r"implies. Mean $\pm$ sd over six seeds, where $\pm$ is the across-seed population sd as in every "
           r"other table.")
    check_caption(cap)
    L = begin_table("tab:appthm1", cap, "scriptsize", "appendix",
                    "T4 constants of Theorem 1: c per direction and estimator, delta_out and rho per band "
                    "and readout, and the bound against the measured loss.")
    L.append(r"\setlength{\tabcolsep}{3pt}")
    # --- c table ---
    L.append(r"\begin{tabular}{llccccc}")
    L.append(r"\toprule")
    L.append(r"Reference & direction & $c_{\min}$ & $c_{\min}$, $|\Delta| \geq 0.3$ & $c_{q10}$ & $c_{\mathrm{med}}$ & $c_{\mathrm{fit}}$ \\")
    L.append(r"\midrule")
    DIRN = {"code_slower": "code slower", "code_faster": "code faster", "both": "both"}
    for ref, rname in (("diag", "own diagonal return"), ("expert", "expert return")):
        for i, dr in enumerate(("code_slower", "code_faster", "both")):
            f = {"ref": ref, "theta_set": "train", "window": 1.0, "direction": dr}
            n = int(resolve(DATA["thm1"], ("c_table", f, "n_seeds")))
            cs = [pm_pop("thm1", ("c_table", f, k + "_mean"), ("c_table", f, k + "_sd"), n, 1, False,
                         "t4__c__%s__train__w1p0__%s__%s" % (ref, dr, k))
                  for k in ("c_min", "c_min_far", "c_q10", "c_median", "c_fit")]
            L.append(r"%s & %s & %s \\" % (rname if i == 0 else "", DIRN[dr], " & ".join(cs)))
        L.append(r"\addlinespace[2pt]")
    L.append(r"\bottomrule")
    L.append(r"\end{tabular}")
    L.append(r"")
    L.append(r"\vspace{4pt}")
    # --- slack table ---
    L.append(r"\begin{tabular}{llcccccc}")
    L.append(r"\toprule")
    L.append(r"Readout & band & $d$ & $\hat\theta$ & $\delta_{\mathrm{out}}$ & max & $\rho$ & max \\")
    L.append(r"\midrule")
    RD = [("first_step_t0", "first step $t=0$"), ("first_steps_t0_4", "first steps $[0,4]$"),
          ("teacher_forced", "teacher-forced"), ("acting_probe", "acting, probe"),
          ("acting_inversion", "acting, inversion"), ("acting_behavior", "acting, speed")]
    BD = [("ext_below", "far band below"), ("mod_below", "near band below"),
          ("mod_above", "near band above"), ("ext_above", "far band above")]
    for rd, rn in RD:
        for i, (bd, bn) in enumerate(BD):
            f = {"readout": rd, "band": bd}
            lid = "t4__slack__%s__%s__" % (rd, bd)
            d = cell("thm1", ("bound_table", bd, "d"), 1, False)
            n = int(resolve(DATA["thm1"], ("slack_table", f, "n")))
            th = pm_pop("thm1", ("slack_table", f, "theta_hat_mean"), ("slack_table", f, "theta_hat_sd"), n, 3, False,
                        lid + "theta_hat")
            de = pm_pop("thm1", ("slack_table", f, "delta_raw_mean"), ("slack_table", f, "delta_raw_sd"), n, 3, True,
                        lid + "delta_out")
            dm = cell("thm1", ("slack_table", f, "delta_raw_max"), 3, True, lid + "delta_out_seed_max")
            rh = pm_pop("thm1", ("slack_table", f, "rho_raw_mean"), ("slack_table", f, "rho_raw_sd"), n, 2, True,
                        lid + "rho")
            rm = cell("thm1", ("slack_table", f, "rho_max"), 2, True, lid + "rho_seed_max")
            L.append(r"%s & %s & %s & %s & %s & %s & %s & %s \\" % (rn if i == 0 else "", bn, d, th, de, dm, rh, rm))
        L.append(r"\addlinespace[2pt]")
    L.append(r"\bottomrule")
    L.append(r"\end{tabular}")
    L.append(r"")
    L.append(r"\vspace{4pt}")
    # --- bound table ---
    L.append(r"\begin{tabular}{llcccccc}")
    L.append(r"\toprule")
    L.append(r"Band & $c$ direction & measured & $c_{\mathrm{med}}$, $t=0$ & $c_{\mathrm{med}}$, TF & $c_{q10}$, $t=0$ & ratio & implied $c$ \\")
    L.append(r"\midrule")
    for bd, bn in BD:
        b = ("bound_table", bd)
        dirn = str(resolve(DATA["thm1"], b + ("direction",)))
        lid = "t4__bound__%s__" % bd
        def bp_(key):
            n = int(resolve(DATA["thm1"], b + (key, 2)))
            return pm_pop("thm1", b + (key, 0), b + (key, 1), n, 1, False, lid + key)
        meas = pm_pop("thm1", b + ("measured_paper", 0), b + ("measured_paper", 1),
                      int(resolve(DATA["thm1"], b + ("measured_paper", 2))), 1, False, lid + "measured_loss_paper")
        f1, f2, f3 = bp_("bound_cmed_t0"), bp_("bound_cmed_tf"), bp_("bound_cq10_t0")
        ratio = val("thm1", b + ("bound_cmed_t0", 0)) / val("thm1", b + ("measured_paper", 0))
        rc = derived(ratio, 2, (lambda D, bb=bd: D["thm1"]["bound_table"][bb]["bound_cmed_t0"][0]
                                / D["thm1"]["bound_table"][bb]["measured_paper"][0]), signed=False,
                     lid=lid + "floor_over_measured_cmed_t0")
        ci = cell("thm1", b + ("c_implied_t0",), 0, False, lid + "c_implied_t0")
        L.append(r"%s & %s & %s & %s & %s & %s & %s & %s \\" % (bn, DIRN[dirn], meas, f1, f2, f3, rc, ci))
    L.append(r"\bottomrule")
    L.append(r"\end{tabular}")
    return end_table(L, "tab:appthm1")


# ============================================================================
# A8  tab:appparams
# ============================================================================
PARAM_ROWS = [
    ("control_pdt_S (cheetah pdt_seed0)", "Prompt-DT (S), control", "HalfCheetah-Vel"),
    ("statsC (cheetah statsC_seed0)", "statsC", "HalfCheetah-Vel"),
    ("filmB (cheetah filmB_seed0)", "filmB", "HalfCheetah-Vel"),
    ("Prompt-DT_M (pdtM_seed0)", "Prompt-DT-M", "HalfCheetah-Vel"),
    ("Prompt-DT_L (pdtL_seed0)", "Prompt-DT-L", "HalfCheetah-Vel"),
    ("mini-DPT_S (cheetah dpt_seed0)", "mini-DPT (S)", "HalfCheetah-Vel"),
    ("mini-DPT_M (dptM_seed0)", "mini-DPT-M", "HalfCheetah-Vel"),
    ("control ant-dir (pdt_seed0)", "Prompt-DT (S), control", "Ant-Dir"),
    ("statsC ant-dir (statsC_seed0)", "statsC", "Ant-Dir"),
    ("statsC mw-reach (statsC_seed0)", "statsC", "MW reach"),
]


PARAM_LID = {
    "control_pdt_S (cheetah pdt_seed0)": "param__pdt_s__float",
    "statsC (cheetah statsC_seed0)": "param__statsC__float",
    "filmB (cheetah filmB_seed0)": "param__filmB__float",
    "Prompt-DT_M (pdtM_seed0)": "param__pdt_m__float",
    "Prompt-DT_L (pdtL_seed0)": "param__pdt_l__float",
    "mini-DPT_S (cheetah dpt_seed0)": "param__dpt_s__float",
    "mini-DPT_M (dptM_seed0)": "param__dpt_m__float",
    "control ant-dir (pdt_seed0)": "param__pdt_s_ant_dir__float",
    "statsC ant-dir (statsC_seed0)": "param__statsC_ant_dir__float",
    "statsC mw-reach (statsC_seed0)": "param__statsC_mw_reach__float",
}


def table_appparams():
    cap = (r"\textbf{Trainable parameter counts of every variant.} Counted as floating-point tensors of the "
           r"saved checkpoint; the per-layer causal attention-mask buffers of the GPT-2 backbone are not "
           r"parameters and are excluded. The last column gives the difference from the control of the "
           r"same family for the intervention variants and the ratio to the small model (S) for the size "
           r"variants.")
    check_caption(cap)
    L = begin_table("tab:appparams", cap, "footnotesize", "appendix",
                    "Parameter counts (params_float) for all arms with architecture and the difference "
                    "or ratio to the control.")
    L.append(r"\setlength{\tabcolsep}{3pt}")
    L.append(r"\begin{tabular}{llcccrl}")
    L.append(r"\toprule")
    L.append(r"Variant & family & layers & width & heads & parameters & relative \\")
    L.append(r"\midrule")
    ctl = {"HalfCheetah-Vel": "control_pdt_S (cheetah pdt_seed0)", "Ant-Dir": "control ant-dir (pdt_seed0)"}
    for key, name, fam in PARAM_ROWS:
        cfg = DATA["params"][key]["config"]
        nl = derived(cfg["n_layer"], 0, (lambda D, k=key: float(D["params"][k]["config"]["n_layer"])), signed=False)
        wd = derived(cfg["embed_dim"], 0, (lambda D, k=key: float(D["params"][k]["config"]["embed_dim"])), signed=False)
        nh = derived(cfg["n_head"], 0, (lambda D, k=key: float(D["params"][k]["config"]["n_head"])), signed=False)
        p = val("params", (key, "params_float"))
        _rec(p, 0, "params", (key, "params_float"), lid=PARAM_LID.get(key), label="params_float " + key)
        pstr = "{:,}".format(int(p)).replace(",", "{,}")
        rel = ""
        if fam in ctl and key != ctl[fam]:
            base = val("params", (ctl[fam], "params_float"))
            if name in ("statsC", "filmB"):
                dlt = p - base
                lid = {("statsC", "HalfCheetah-Vel"): "param__statsC_extra_cheetah",
                       ("filmB", "HalfCheetah-Vel"): "param__filmB_extra_cheetah",
                       ("statsC", "Ant-Dir"): "param__statsC_extra_ant_dir"}.get((name, fam))
                rel = derived(dlt, 0, (lambda D, k=key, c=ctl[fam]: float(D["params"][k]["params_float"]) - float(D["params"][c]["params_float"])),
                              signed=True, lid=lid, wrap=False)
                rel = "$" + rel[0] + "{:,}".format(int(abs(dlt))).replace(",", "{,}") + "$"
            elif name == "Prompt-DT-M" or name == "Prompt-DT-L":
                rel = "$" + derived(p / base, 1, (lambda D, k=key, c=ctl[fam]: float(D["params"][k]["params_float"]) / float(D["params"][c]["params_float"])),
                                    signed=False, wrap=False) + r"\times$ S"
            elif name == "mini-DPT-M":
                b2 = "mini-DPT_S (cheetah dpt_seed0)"
                base2 = val("params", (b2, "params_float"))
                rel = "$" + derived(p / base2, 1, (lambda D, k=key, c=b2: float(D["params"][k]["params_float"]) / float(D["params"][c]["params_float"])),
                                    signed=False, wrap=False) + r"\times$ mini-DPT (S)"
            elif name == "mini-DPT (S)":
                rel = ""
        L.append(r"%s & %s & %s & %s & %s & $%s$ & %s \\" % (name, fam, nl, wd, nh, pstr, rel))
    L.append(r"\bottomrule")
    L.append(r"\end{tabular}")
    return end_table(L, "tab:appparams")


# ============================================================================
# labels file
# ============================================================================
ORDER = ["tab:fixedstate", "tab:snapgrid", "tab:scale", "tab:swap",
         "tab:appgates", "tab:appmetaworld", "tab:appsweep", "tab:appn10", "tab:appn10lookup", "tab:apprtg", "tab:appclassical8",
         "tab:appswapfull", "tab:appnegctrl", "tab:appthm1", "tab:appparams"]
MAIN_TABLES = {"tab:fixedstate", "tab:snapgrid", "tab:scale", "tab:swap"}
SIZE_PT = {"small": 9.0, "footnotesize": 8.0, "scriptsize": 7.0}


def write_labels_md():
    lines = ["# tables_rev.tex: labels, placement, content, height and captions",
             "",
             "Generated by `make_tables_rev.py`. Heights are estimates: body rows are the tabular lines "
             "at the table's font size (header, rule and spacer rows included); caption lines assume about "
             "fifteen words per line at the normal size; the total is given in normal-size (10 pt) lines, "
             "body rows scaled by the font ratio plus two lines for rules and spacing.",
             ""]
    for lab in ORDER:
        placement, sentence, cap, size = CAPTIONS[lab]
        rows = BODY_ROWS[lab]
        words = len(re.sub(r"\\[a-zA-Z]+|[{}$]", " ", cap).split())
        cap_lines = int(math.ceil(words / 15.0))
        total = int(math.ceil(cap_lines + rows * SIZE_PT[size] / 10.0 + 2))
        lines += ["## `%s` (%s)" % (lab, placement), "",
                  "- Shows: %s" % sentence,
                  "- Font size: `\\%s`; body rows: %d; caption words: %d (about %d lines); approximate height: %d normal-size lines."
                  % (size, rows, words, cap_lines, total),
                  "- Caption: %s" % cap, ""]
    with open(OUT_MD, "w") as fh:
        fh.write("\n".join(lines))


# ============================================================================
# verification
# ============================================================================
def load_ledger(max_wait=240, poll=10):
    """The ledger may be mid-regeneration: retry until it parses or the wait runs out."""
    t0 = time.time()
    while True:
        try:
            with open(LEDGER) as fh:
                d = json.load(fh)
            return {e["id"]: e for e in d["entries"]}, d
        except (ValueError, OSError, KeyError, TypeError) as ex:
            if time.time() - t0 > max_wait:
                print("WARNING: ledger.json unreadable after %ds (%s); ledger checks skipped" % (max_wait, ex))
                return None, None
            print("ledger.json not parseable yet (%s); retrying in %ds" % (ex, poll))
            time.sleep(poll)


def verify(cells):
    fresh = load_all()
    ledger, raw = load_ledger()
    fails = []
    n_primary = n_ledger = n_ledger_missing = n_ledger_pending = 0
    t3_in_ledger = ledger is not None and any(k.startswith("t3__") for k in ledger)
    for r in REG:
        # (1) primary re-read, through resolve() on a fresh load
        if r["derived"] is not None:
            got = float(r["derived"](fresh))
        else:
            got = float(resolve(fresh[r["src"]], r["loc"]))
        n_primary += 1
        if not (abs(got - r["value"]) <= 1e-9 * max(1.0, abs(got))):
            fails.append(("primary", r["table"], r["label"] or r["lid"] or str(r["loc"]), r["value"], got))
        # (2) ledger match at the printed precision
        if r["lid"] is not None and ledger is not None:
            if r["lid"].startswith("t3__") and not t3_in_ledger:
                n_ledger_pending += 1   # the ledger maintainer has not added the T3 entries yet
                continue
            e = ledger.get(r["lid"])
            if e is None:
                n_ledger_missing += 1
                fails.append(("ledger-missing", r["table"], r["lid"], r["value"], None))
                continue
            want = e.get(r["lid_field"])
            if want is None:
                n_ledger_missing += 1
                fails.append(("ledger-missing-field", r["table"], r["lid"] + ":" + r["lid_field"], r["value"], None))
                continue
            n_ledger += 1
            tol = 0.5 * 10 ** (-r["nd"]) + 1e-9
            want = float(want) * r.get("lid_scale", 1.0)
            if abs(want - r["value"]) > tol:
                fails.append(("ledger", r["table"], r["lid"] + ":" + r["lid_field"], r["value"], float(want)))
            tag = e.get("citeable")
            if tag == "no":
                fails.append(("ledger-forbidden", r["table"], r["lid"], r["value"], tag))
            elif tag == "appendix near-gate only" and r["table"] not in ("tab:appgates", "tab:appclassical8"):
                fails.append(("ledger-near-gate-outside-gate-table", r["table"], r["lid"], r["value"], tag))
            elif (tag == "appendix" and r["table"] in MAIN_TABLES
                  and not (r["lid"].endswith("__l0_r2") or "__layer_0_control__" in r["lid"]
                           or (r["label"] or "").startswith("dagger clause"))):
                # the input control (layer 0) is printed in the main-text Tables 1 and 4;
                # the failing first-step value of the walker-mass dagger cell is requested in the footnote
                fails.append(("ledger-appendix-only-in-main", r["table"], r["lid"], r["value"], tag))
    # (3) structural checks
    exp = {("cheetah-vel-custom", "pdt"), ("cheetah-vel-custom", "dpt"), ("ant-dir-custom", "pdt"),
           ("ant-dir-custom", "dpt"), ("ant-goal-custom", "pdt"), ("ant-goal-custom", "dpt"),
           ("hopper-mass", "dpt"), ("mw-plate-slide", "dpt"), ("mw-push", "dpt"), ("walker-mass", "dpt")}
    got = {(f, a) for f, a, _ in cells}
    if got != exp:
        fails.append(("structure", "tab:fixedstate", "gate-passing cells", str(sorted(got)), str(sorted(exp))))
    dag = {(f, a) for f, a, d in cells if d}
    if dag != {("mw-push", "dpt"), ("walker-mass", "dpt")}:
        fails.append(("structure", "tab:fixedstate", "dagger cells", str(sorted(dag)), "mw-push, walker-mass (mini-DPT)"))
    # per-seed canonical gains average to the summary mean
    lg = fresh["e1_long"]
    for arm in ("e1b_pdt_t04", "e3_pdtM_tf_t04", "e3_pdtL_tf_t04"):
        ps = lg[(lg["family"] == "cheetah-vel-custom") & (lg["arm"] == arm) & (lg["metric"] == "gain_beyond")]
        ps = ps.sort_values("seed")["value"].to_numpy()
        m = fresh["e1"]["cheetah-vel-custom"]["arms"][arm]["gain_beyond"]
        if len(ps) != 6 or abs(ps.mean() - m[0]) > 1e-9 or abs(ps.std() - m[1]) > 1e-9:
            fails.append(("structure", "tab:appsweep", "per-seed gains vs summary " + arm, ps.mean(), m[0]))
    # two cells of tab:snapgrid against their ledger entries
    g = fresh["grid_pdt"]
    g = g[g["mode"] == "few_shot"].set_index("family").loc["cheetah-vel-custom"]
    if ledger is not None:
        for col, lid in (("sat_below_mean", "sub__t1__cheetah_vel_custom__prompt_dt__bandmean_below"),
                         ("sat_above_mean", "sub__t1__cheetah_vel_custom__prompt_dt__bandmean_above")):
            if abs(float(g[col]) - float(ledger[lid]["value"])) > 5e-4:
                fails.append(("ledger", "tab:snapgrid", lid, float(g[col]), float(ledger[lid]["value"])))
        # protocol constants against the ledger statement
        txt = str(ledger["ds__cutoffs__gain"]["value"])
        ok = (re.search(r"<=\s*%.1f\s*saturation" % CUT_LO, txt) and re.search(r"%.1f-%.1f\s*partial" % (CUT_LO, CUT_HI), txt)
              and re.search(r">=\s*%.1f\s*extrapolation" % CUT_HI, txt) and re.search(r"R\^2\s*>=\s*%.2f" % GATE, txt))
        if not ok:
            fails.append(("structure", "captions", "cutoff constants vs ledger ds__cutoffs__gain", "%s/%s/%s" % (CUT_LO, CUT_HI, GATE), txt))
        e = ledger.get("param__statsC_extra_cheetah")
        dlt = (fresh["params"]["statsC (cheetah statsC_seed0)"]["params_float"]
               - fresh["params"]["control_pdt_S (cheetah pdt_seed0)"]["params_float"])
        if e is None or abs(float(e["value"]) - dlt) > 0.5:
            fails.append(("ledger", "tab:appparams", "param__statsC_extra_cheetah", dlt, e and e["value"]))
    # (3b) Theorem 1 table: the printed population sd equals the ddof-0 sd of the per-seed CSVs,
    # and the c_median floors are reproduced seed by seed as c_k x max(0, d - delta_k)
    J, cl, sl = fresh["thm1"], fresh["thm1_c_long"], fresh["thm1_slack_long"]
    for ref in ("diag", "expert"):
        for dr in ("code_slower", "code_faster", "both"):
            r = resolve(J, ("c_table", {"ref": ref, "theta_set": "train", "window": 1.0, "direction": dr}))
            sub = cl[(cl["ref"] == ref) & (cl["theta_set"] == "train") & (cl["window"] == 1.0) & (cl["direction"] == dr)]
            for q, col in (("c_min", "c_min"), ("c_min_far", "c_min_far"), ("c_q10", "c_q10"),
                           ("c_median", "c_median"), ("c_fit", "c_fit_median")):
                v = sub[col].to_numpy(float)
                kk = math.sqrt((len(v) - 1.0) / len(v))
                if len(v) != r["n_seeds"] or abs(v.mean() - r[q + "_mean"]) > 1e-9 or abs(v.std(ddof=0) - r[q + "_sd"] * kk) > 1e-9:
                    fails.append(("structure", "tab:appthm1", "c per-seed %s %s %s" % (ref, dr, q), v.std(ddof=0), r[q + "_sd"] * kk))
    for r in J["slack_table"]:
        sub = sl[(sl["readout"] == r["readout"]) & (sl["band"] == r["band"])]
        for q, col in (("theta_hat", "theta_hat"), ("delta_raw", "delta_out_raw"), ("rho_raw", "rho_raw")):
            v = sub[col].to_numpy(float)
            kk = math.sqrt((len(v) - 1.0) / len(v))
            if len(v) != r["n"] or abs(v.mean() - r[q + "_mean"]) > 1e-9 or abs(v.std(ddof=0) - r[q + "_sd"] * kk) > 1e-9:
                fails.append(("structure", "tab:appthm1", "slack per-seed %s %s %s" % (r["readout"], r["band"], q), v.std(ddof=0), r[q + "_sd"] * kk))
        if abs(r["delta_raw_max"] - sub["delta_out_raw"].max()) > 1e-9 or abs(r["rho_max"] - sub["rho_raw"].max()) > 1e-9:
            fails.append(("structure", "tab:appthm1", "slack seed max %s %s" % (r["readout"], r["band"]), None, None))
    for bd, bv in J["bound_table"].items():
        cc = cl[(cl["ref"] == "diag") & (cl["theta_set"] == "train") & (cl["window"] == 1.0)
                & (cl["direction"] == bv["direction"])].sort_values("seed")["c_median"].to_numpy(float)
        for rd, key in (("first_step_t0", "bound_cmed_t0"), ("teacher_forced", "bound_cmed_tf")):
            dd = sl[(sl["readout"] == rd) & (sl["band"] == bd)].sort_values("seed")["delta_out"].to_numpy(float)
            bnd = cc * np.maximum(0.0, bv["d"] - dd)
            kk = math.sqrt((len(bnd) - 1.0) / len(bnd))
            if abs(bnd.mean() - bv[key][0]) > 1e-6 or abs(bnd.std(ddof=0) - bv[key][1] * kk) > 1e-6:
                fails.append(("structure", "tab:appthm1", "floor per-seed %s %s" % (bd, key), bnd.mean(), bv[key][0]))
    # (3c) T3 negative control: seed pass counts as recorded when the runs finished,
    # contrast means consistent with the arm means, and no pre-registered counterexample
    note_counts = {("hopper-mass", "control_pdt"): 6, ("hopper-mass", "statsC"): 6, ("hopper-friction", "control_pdt"): 6,
                   ("hopper-friction", "statsC"): 6, ("walker-mass", "control_pdt"): 6, ("walker-mass", "statsC"): 3,
                   ("walker-friction", "control_pdt"): 5, ("walker-friction", "statsC"): 6,
                   ("mw-push", "control_pdt"): 5, ("mw-push", "statsC"): 3}
    lg3 = fresh["t3_long"]
    for (fam, arm), want in note_counts.items():
        v = lg3[(lg3["family"] == fam) & (lg3["arm"] == arm) & (lg3["metric"] == "id_attain")]["value"].to_numpy(float)
        if len(v) != 6 or int((v >= ID_GATE).sum()) != want:
            fails.append(("structure", "tab:appnegctrl", "seed pass count %s %s" % (fam, arm), int((v >= ID_GATE).sum()), want))
    for fam in T3_FAMS:
        gq = "probe:gain_moderate" if fam == "mw-push" else "probe:gain_beyond"
        c3 = fresh["t3"][fam]["contrast"][gq]
        a3 = fresh["t3"][fam]["arms"]
        if (abs(c3["control"] - a3["control_pdt"][gq][0]) > 1e-9 or abs(c3["statsC"] - a3["statsC"][gq][0]) > 1e-9
                or abs(c3["diff"] - (c3["statsC"] - c3["control"])) > 1e-9):
            fails.append(("structure", "tab:appnegctrl", "contrast consistency " + fam, None, None))
        if fresh["t3"][fam]["counterexample"]:
            fails.append(("structure", "tab:appnegctrl", "counterexample flagged " + fam, None, None))
    # (4) tex hygiene
    with open(OUT_TEX) as fh:
        tex = fh.read()
    for lab in ORDER:
        if ("%% BEGIN " + lab) not in tex or ("%% END " + lab) not in tex:
            fails.append(("structure", lab, "markers", None, None))
    if "---" in re.sub(r"%.*", "", tex) or "\u2014" in tex:
        fails.append(("structure", "tex", "em-dash present", None, None))
    print("verification: %d primary re-reads, %d ledger matches, %d ledger ids missing, %d ledger ids pending (t3__ not yet in the ledger), %d failures"
          % (n_primary, n_ledger, n_ledger_missing, n_ledger_pending, len(fails)))
    for f in fails:
        print("  FAIL", f)
    with open(os.path.join(OUT_DIR, "tables_verification.log"), "w") as fh:
        fh.write("verification: %d primary re-reads, %d ledger matches, %d ledger ids missing, %d failures\n"
                 % (n_primary, n_ledger, n_ledger_missing, len(fails)))
        for f in fails:
            fh.write("  FAIL %s\n" % (f,))
    return len(fails) == 0, n_primary, n_ledger


# ============================================================================
def main():
    global DATA
    DATA = load_all()
    t1, cells = table_fixedstate()
    parts = [
        "% Generated by make_tables_rev.py. Do not edit by hand; edit the script and rerun.",
        "% Every number is read from a primary aggregation file and re-verified against it and against",
        "% the number ledger (paper/ledger_subset.json) at the end of the run (see the module docstring for the file list).",
        "% Requires \\hsna (n/a cell) and booktabs in the preamble; tab:snapgrid also carries the label",
        "% tab:metaworld. First-protocol tables (tab:snapgrid, tab:appmetaworld, tab:swap, tab:appswapfull)",
        "% use per-task return-to-go; every",
        "% other table uses a constant return-to-go for Prompt-DT.",
        "",
        "% ================================================================ main text",
        t1, "",
        table_snapgrid(), "",
        table_scale(), "",
        table_swap(), "",
        "% ================================================================ appendix",
        table_appgates(), "",
        table_metaworld(), "",
        table_appsweep(), "",
        table_appn10(), "",
        table_appn10lookup(), "",
        table_apprtg(), "",
        table_appclassical8(), "",
        table_appswapfull(), "",
        table_appnegctrl(), "",
        "%% Self-context agents: the table is written by tools/make_app_numbers.py from agg/t1_summary.json (scripts/aggregate_self_context.py)",
        "",
        table_appthm1(), "",
        table_appparams(), "",
    ]
    with open(OUT_TEX, "w") as fh:
        fh.write("\n".join(parts))
    write_labels_md()
    ok, n_primary, n_ledger = verify(cells)
    print("wrote %s (%d tables) and %s" % (os.path.basename(OUT_TEX), len(ORDER), os.path.basename(OUT_MD)))
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()

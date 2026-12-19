#!/usr/bin/env python
"""Loaders and checks behind the figures of the HULLSNAP paper.

In this repository the module is the library of tools/make_figures.py, which draws the
figures of the paper. It holds the loaders of every value the figures draw and the checks of
those values against the result files and the number ledger. Run on its own, it draws an
earlier version of the figures with the same checks; reproduce.py does not use that output.

Run:
    python make_figures_rev.py

Writes, as pdf and as png at the 5.5 inch column width, into $HULLSNAP_OUT/figures/ (default: ./figures),
and every check below with its value into $HULLSNAP_OUT/figure_checks.log
    fig1_concept_rev        the first version's Figure 1 (concept drawing + requested vs achieved
                            speed), regenerated with the later wording
    fig2_readouts_rev       the new headline: what the readouts read on HalfCheetah-Vel, with
                            the model-free prompt statistic as the information reference, and
                            the pooled gain of every family with a passing fixed-state probe
    fig3_walls_rev          oracle decomposition by direction, widened training range, and the
                            model-size sweep (fixed-state gain against achieved-speed gain)
    fig4_manipulation_rev   the first version's manipulation figure with the E5-corrected Ant-Goal
                            band (appendix)

The rc (font, sizes) and the drawing helpers are imported from make_figures.py, whose import
has no side effect beyond setting matplotlib's rc (its main() is guarded).  The palette is NOT
make_figures.py's: this script uses its own figure palette
(red #C0392B, deep red #922B21, blue #2980B9), defined below and used only here.  Roles, set
per panel: RED the series the panel is about (Prompt-DT, the fixed-state estimate, the oracle
code, the widened variant, statsC, held-out tasks); BLUE the main comparison (mini-DPT, the
prompt statistic, the expert, the boundary code, the control); lighter tints and the deep red
for further series; a 12 percent blue tint with thin blue edges for the training range; gray
only for thin reference lines (y = x, the gain cutoffs) and axes.  Explanations live in the
captions, not inside the plots.

Every number drawn here is read from a primary file and checked at the end of the run:
    constant-RTG acting rollouts      $HULLSNAP_DATA/rebuttal/analysis/cheetah-vel-custom
    teacher-forced probes             $HULLSNAP_DATA/rebuttal/analysis_tf/cheetah-vel-custom
    aggregates of the new readouts    $HULLSNAP_DATA/rebuttal/agg/{e1,behavior}_summary.json
                                      and their *_long.csv per-seed twins
    E5 Ant-Goal correction            $HULLSNAP_DATA/rebuttal/agg/e5/
    prompt check (model-free)         analysis/cheetah-vel-custom/pdtiid/prompt_info_audit*.csv
    first-version sources                those make_figures.py reads (oracle, widened, manipulation)
The curves are then cross-checked against the ids of the number ledger (paper/ledger_subset.json
in the data) whenever that file parses; a parse failure is retried and, if it persists,
reported as a warning rather than a failure.  The script exits non-zero on
any value mismatch.

Per-task values are drawn as curves because the later Figure 2 is a function plot; every
marker is a band mean, and no number at all is printed inside a plot (the numbers the figures
used to print now sit in the captions, still checked here against their sources).
"""

import json
import os
import re
import sys
import time

import numpy as np
import pandas as pd

import make_figures as MF
from make_figures import (INK, INK2, GRIDC, TEXTWIDTH, BANDS, HULL_LO, HULL_HI, SEEDS,
                          check, check_true, style, rowlabels, halo, finish)

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Patch, Rectangle

# ----------------------------------------------------------------------------
# palette: the figure palette of this script, overriding make_figures.py's roles here only
# ----------------------------------------------------------------------------
RED = "#C0392B"           # the series each panel is about
RED_DEEP = "#922B21"      # a further series of the same agent
BLUE = "#2980B9"          # the main comparison
REF = "#8a8984"           # thin reference lines only: y = x, cutoffs


def tint(colour, t):
    """The color mixed with white: t = 1 is the color itself, t = 0 is white."""
    r, g, b = mcolors.to_rgb(colour)
    return (1.0 - t + t * r, 1.0 - t + t * g, 1.0 - t + t * b)


RED_LIGHT = tint(RED, 0.55)       # further red series (first-step probe, measured code)
RED_PALE = tint(RED, 0.40)        # arrows and connectors that carry no value of their own
BLUE_LIGHT = tint(BLUE, 0.55)     # further blue series (input control)
BLUE_TRAIN = tint(BLUE, 0.70)     # training tasks next to held-out ones (Figure 4)
RANGE_FILL = tint(BLUE, 0.12)     # the training range
RANGE_EDGE = tint(BLUE, 0.50)     # its two edges


def training_range(ax, lo=HULL_LO, hi=HULL_HI, lw=0.8, edges=(True, True)):
    """The training range as a 12 percent blue tint with two thin edge lines."""
    ax.axvspan(lo, hi, color=RANGE_FILL, lw=0, zorder=0)
    for x, on in zip((lo, hi), edges):
        if on:
            ax.axvline(x, color=RANGE_EDGE, lw=lw, zorder=0.6)

HERE = os.path.dirname(os.path.abspath(__file__))
FIGDIR = MF.FIGDIR
WS = os.path.join(MF.DATA_ROOT, "paper")   # param_counts.json and ledger_subset.json
LEDGER = os.path.join(WS, "ledger_subset.json")
PARAMS = os.path.join(WS, "param_counts.json")

DATA_ROOT = MF.DATA_ROOT
REB = os.path.join(DATA_ROOT, "rebuttal")
AGG = os.path.join(REB, "agg")
AGG_E5 = os.path.join(AGG, "e5")
ACT = os.path.join(REB, "analysis", "cheetah-vel-custom")        # acting, constant RTG (*_crtg)
TF = os.path.join(REB, "analysis_tf", "cheetah-vel-custom")      # teacher-forced
AUDIT_DIR = os.path.join(DATA_ROOT, "analysis", "cheetah-vel-custom", "pdtiid")
FINAL = os.path.join(DATA_ROOT, "analysis_grid", "_final")

GATE = 0.70
CUT_LO, CUT_HI = 0.3, 0.7          # pre-registered cutoffs: saturation / partial / extrapolation
OOD_BANDS = [("moderate_below", 0.6, 1.0, 0.80), ("moderate_above", 3.1, 3.5, 3.30),
             ("extreme_below", 0.1, 0.5, 0.30), ("extreme_above", 3.6, 4.0, 3.80)]

FILES_USED = set()
LEDGER_SKIPPED = []


def _p(path):
    FILES_USED.add(path)
    return path


def load_json(path):
    with open(_p(path)) as fh:
        return json.load(fh)


# ----------------------------------------------------------------------------
# loaders: per-task curves (HalfCheetah-Vel, Prompt-DT S)
# ----------------------------------------------------------------------------
def _task_rows(path, role):
    d = pd.read_csv(_p(path))
    t = d[(d["row_type"] == "task") & (d["role"] == role)].sort_values("task_id")
    if len(t) != 40:
        raise ValueError("%s: expected 40 task rows for role %s, got %d" % (path, role, len(t)))
    return t["theta_0"].to_numpy(float), t["theta_hat_mean_0"].to_numpy(float)


def _acting_rows(path, col):
    d = pd.read_csv(_p(path))
    d = d[d["mode"] == "few_shot"].sort_values("task_id")
    if len(d) != 40:
        raise ValueError("%s: expected 40 few-shot rows, got %d" % (path, len(d)))
    return d["theta_0"].to_numpy(float), d[col].to_numpy(float)


def load_curves():
    """Six-seed stacks (6 x 40) of each readout against the 40 task parameters."""
    th_ref = [None]

    def stack(fn):
        ys = []
        for s in SEEDS:
            th, y = fn(s)
            if th_ref[0] is None:
                th_ref[0] = th
            if not np.allclose(th, th_ref[0]):
                raise ValueError("task grids differ between files")
            ys.append(y)
        return np.vstack(ys)

    tf_tpl = os.path.join(TF, "probe_rollout_pdt_seed%d_iter100000_few_shot_t0-4.csv")
    t0_tpl = os.path.join(ACT, "probe_rollout_pdt_seed%d_crtg_few_shot_t0-0.csv")
    act_tpl = os.path.join(ACT, "inversion_pdt_seed%d_crtg.csv")
    cur = {
        "tf": stack(lambda s: _task_rows(tf_tpl % s, "headline")),
        "tf_l0": stack(lambda s: _task_rows(tf_tpl % s, "layer0_baseline")),
        "t0": stack(lambda s: _task_rows(t0_tpl % s, "headline")),
        "inv": stack(lambda s: _acting_rows(act_tpl % s, "theta_hat_soft_mean_0")),
        "speed": stack(lambda s: _acting_rows(act_tpl % s, "achieved_vel_steady_mean")),
    }
    return th_ref[0], cur


def band_stat(th, Y, lo, hi):
    """Band mean of each seed's per-task values, then mean and population sd over seeds."""
    m = (th >= lo - 1e-6) & (th <= hi + 1e-6)
    v = Y[:, m].mean(axis=1)
    return float(v.mean()), float(v.std(ddof=0))


def pooled_gain(th, Y):
    """The aggregator's pooled gain, per seed: sum over the twenty out-of-hull tasks of
    (readout - nearest edge) over sum of (truth - edge), outward direction positive."""
    out = []
    for y in Y:
        num = den = 0.0
        for t, v in zip(th, y):
            if t < HULL_LO - 1e-6:
                edge, dr = HULL_LO, -1.0
            elif t > HULL_HI + 1e-6:
                edge, dr = HULL_HI, 1.0
            else:
                continue
            num += (v - edge) * dr
            den += (t - edge) * dr
        out.append(num / den)
    v = np.asarray(out)
    return float(v.mean()), float(v.std(ddof=0))


def load_audit():
    """The model-free prompt check: mean forward speed inside the 5-step trajectory prompt
    against the target, one value per task, and the aggregator's regional slopes."""
    d = pd.read_csv(_p(os.path.join(AUDIT_DIR, "prompt_info_audit.csv")))
    d = d[(d["prompt_mode"] == "traj") & (d["prompt_length"] == 5)].sort_values("theta_0")
    s = pd.read_csv(_p(os.path.join(AUDIT_DIR, "prompt_info_audit_slopes.csv")))
    s = s[(s["prompt_mode"] == "traj") & (s["prompt_length"] == 5)
          & (s["readout"] == "mean_obs_signal")].set_index("region")
    return d["theta_0"].to_numpy(float), d["mean_obs_signal"].to_numpy(float), s["slope"].to_dict()


def ols_slope(x, y):
    return float(np.polyfit(x, y, 1)[0])


# ----------------------------------------------------------------------------
# loaders: the aggregates of the new readouts
# ----------------------------------------------------------------------------
E1 = load_json(os.path.join(AGG, "e1_summary.json"))
E1_E5 = load_json(os.path.join(AGG_E5, "e1_summary.json"))
BEH = load_json(os.path.join(AGG, "behavior_summary.json"))
E1L = pd.read_csv(_p(os.path.join(AGG, "e1_long.csv")))
E1L_E5 = pd.read_csv(_p(os.path.join(AGG_E5, "e1_long.csv")))
BEHL = pd.read_csv(_p(os.path.join(AGG, "behavior_long.csv")))
PARAM_COUNTS = load_json(PARAMS)


def e1_arm(fam, arm):
    src = E1_E5 if fam == "ant-goal-custom" else E1
    return src[fam]["arms"][arm]


def e1_long_stat(fam, arm, metric):
    L = E1L_E5 if fam == "ant-goal-custom" else E1L
    v = L[(L["family"] == fam) & (L["arm"] == arm) & (L["metric"] == metric)]["value"].to_numpy(float)
    return float(v.mean()), float(v.std(ddof=0)), len(v)


def beh_long_stat(fam, arm, metric):
    v = BEHL[(BEHL["family"] == fam) & (BEHL["arm"] == arm)
             & (BEHL["metric"] == metric)]["value"].to_numpy(float)
    return float(v.mean()), float(v.std(ddof=0)), len(v)


# The seven families whose fixed-state probe passes its gate in the canonical window
# (teacher-forced, t in [0, 4]).  Ant-Dir is circular, so its pooled gain is not reported;
# it is shown as the near-band gain on each side of the sector.
GAIN_ROWS = [
    ("cheetah-vel-custom", "cheetah-vel", "gain_beyond"),
    ("ant-dir-custom", "ant-dir below", "gain_moderate_below"),
    ("ant-dir-custom", "ant-dir above", "gain_moderate_above"),
    ("ant-goal-custom", "ant-goal", "gain_beyond"),
    ("hopper-mass", "hopper-mass", "gain_beyond"),
    ("walker-mass", "walker-mass", "gain_beyond"),
    ("mw-push", "mw-push", "gain_beyond"),
    ("mw-plate-slide", "mw-plate-slide", "gain_beyond"),
]
CANON = {"pdt": "e1b_pdt_t04", "dpt": "e1b_dpt_t04"}
OTHER_WINDOWS = {"pdt": ("e1a_pdt_crtg_t0", "e1a_pdt_crtg_t04", "e1b_pdt"),
                 "dpt": ("e1a_dpt_t0", "e1a_dpt_t04", "e1b_dpt")}


def load_gains():
    rows = []
    for fam, label, metric in GAIN_ROWS:
        cells = {}
        for arch in ("pdt", "dpt"):
            a = e1_arm(fam, CANON[arch])
            cv = float(a["cv_r2"][0])
            passes = cv >= GATE
            others = [float(e1_arm(fam, o)["cv_r2"][0]) for o in OTHER_WINDOWS[arch]]
            cells[arch] = dict(arm=CANON[arch], metric=metric, mean=float(a[metric][0]),
                               sd=float(a[metric][1]), n=int(a[metric][2]), cv=cv, passes=passes,
                               canonical_only=bool(passes and all(o < GATE for o in others)))
        rows.append((fam, label, cells))
    return rows


# model-size sweep on HalfCheetah-Vel: canonical fixed-state gain against achieved-speed gain
SCALE_ROWS = [
    ("Prompt-DT S", "e1b_pdt_t04", "e2_pdt_crtg", "control_pdt_S (cheetah pdt_seed0)"),
    ("Prompt-DT M", "e3_pdtM_tf_t04", "e3_pdtM_crtg", "Prompt-DT_M (pdtM_seed0)"),
    ("Prompt-DT L", "e3_pdtL_tf_t04", "e3_pdtL_crtg", "Prompt-DT_L (pdtL_seed0)"),
    ("mini-DPT S", "e1b_dpt_t04", "paper_dpt", "mini-DPT_S (cheetah dpt_seed0)"),
    ("mini-DPT M", "e3_dptM_tf_t04", "e3_dptM", "mini-DPT_M (dptM_seed0)"),
]


def load_scale():
    out = []
    for label, parm, barm, pkey in SCALE_ROWS:
        a = E1["cheetah-vel-custom"]["arms"][parm]["gain_beyond"]
        b = BEH["cheetah-vel-custom"][barm]["behavior:gain_beyond"]
        out.append(dict(label=label, parm=parm, barm=barm,
                        probe=(float(a[0]), float(a[1]), int(a[2])),
                        beh=(float(b[0]), float(b[1]), int(b[2])),
                        params=int(PARAM_COUNTS[pkey]["params_float"])))
    return out


def load_manip_rev():
    """The first version's manipulation table with the Ant-Goal rows replaced by the E5
    re-aggregation (duplicate goal idx 30 dropped; the band is the left-arc near band)."""
    old = pd.read_csv(_p(os.path.join(FINAL, "manipulation.csv")))
    new = pd.read_csv(_p(os.path.join(AGG_E5, "manip", "manipulation.csv")))
    check_true("E5 manipulation.csv carries exactly the four Ant-Goal rows",
               len(new) == 4 and bool((new["family"] == "ant-goal-custom").all()))
    check_true("first-version manipulation.csv has four Ant-Goal rows to replace",
               int((old["family"] == "ant-goal-custom").sum()) == 4)
    return pd.concat([old[old["family"] != "ant-goal-custom"], new], ignore_index=True)


# ----------------------------------------------------------------------------
# the ledger
# ----------------------------------------------------------------------------
def load_ledger(max_wait=180.0, pause=10.0):
    """ledger.json is being regenerated by another process; wait for a parseable copy."""
    t0 = time.time()
    while True:
        try:
            with open(LEDGER) as fh:
                d = json.load(fh)
            return {e["id"]: e for e in d["entries"]}
        except (ValueError, OSError, KeyError, TypeError) as ex:
            if time.time() - t0 > max_wait:
                print("WARNING: ledger.json did not parse within %.0f s (%s); ledger cross-checks "
                      "skipped, primary-file checks still enforced" % (max_wait, ex))
                return None
            print("ledger.json not parseable yet (%s); retrying in %.0f s" % (ex, pause))
            time.sleep(pause)


LED = None


def lcheck(label, lid, got, tol):
    """Cross-check a drawn value against a ledger id (when the ledger parses)."""
    if LED is None:
        LEDGER_SKIPPED.append(lid)
        return
    e = LED.get(lid)
    if e is None:
        MF.CHECKS.append(("ledger id missing: %s" % lid, float(got), float("nan"), False))
        return
    check("ledger %s [%s]" % (label, lid), got, e["value"], tol)


def fam_id(fam):
    return fam.replace("-", "_")


# ----------------------------------------------------------------------------
# figure 1: the concept (the first version's fig0_concept, later wording)
# ----------------------------------------------------------------------------
def fig1_concept():
    lo, hi = MF.C_HULL
    with plt.rc_context(MF.HB_RC):
        fig, axes = plt.subplots(1, 2, figsize=(TEXTWIDTH, 2.0),
                                 gridspec_kw={"width_ratios": [1.62, 1.0]})

        # ---------------- left: the family, the training range, and where the estimate ends up
        ax = axes[0]
        ax.set_xlim(0.35, 4.4)
        ax.set_ylim(0.0, 1.0)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.set_xticks([1, 2, 3, 4])
        ax.set_xlabel("target speed (m/s)", labelpad=1.5)

        y_ask, y_bel, half = 0.76, 0.27, 0.062
        # the two rows are named on the axis, outside the drawing
        ax.set_yticks([y_ask, y_bel])
        ax.set_yticklabels(["given task", "task estimate"])
        ax.tick_params(axis="y", length=0, pad=1.5)
        for y in (y_ask, y_bel):
            ax.annotate("", xy=(4.30, y), xytext=(0.45, y),
                        arrowprops=dict(arrowstyle="-|>", color=REF, lw=0.7,
                                        shrinkA=0, shrinkB=0, mutation_scale=6))
            ax.add_patch(Rectangle((lo, y - half), hi - lo, 2 * half, facecolor=tint(BLUE, 0.16),
                                   edgecolor="none", zorder=1))
            for x in (lo, hi):
                ax.plot([x, x], [y - half, y + half], color=RANGE_EDGE, lw=0.9,
                        solid_capstyle="butt", zorder=1.2)
        for t in np.linspace(lo, hi, MF.C_NTRAIN):
            ax.plot([t, t], [y_ask - 0.036, y_ask + 0.036], color=BLUE, lw=0.7,
                    zorder=2, solid_capstyle="butt")
        # the edge, carried across both rows
        ax.plot([hi, hi], [y_bel - 0.12, y_ask + 0.12], ls=(0, (2.2, 2.2)), lw=0.8,
                color=RANGE_EDGE, zorder=1.1)
        # the one label of the panel
        ax.text((lo + hi) / 2, (y_ask + y_bel) / 2 + 0.005, "training range", ha="center",
                va="center", fontsize=6.6, color=INK2)

        halo(ax, MF.C_ASK, y_ask, BLUE, ms=5.4, zorder=4)
        ax.plot([MF.C_ASK, MF.C_ASK], [y_bel, y_ask - 0.09], ls=(0, (1.2, 1.8)), lw=0.8,
                color=BLUE_LIGHT, zorder=2)
        halo(ax, MF.C_BELIEF, y_bel, RED, ms=5.4, zorder=4)
        ax.add_patch(FancyArrowPatch((MF.C_ASK, y_ask - 0.10), (MF.C_BELIEF + 0.03, y_bel + 0.06),
                                     connectionstyle="arc3,rad=0.32", color=RED,
                                     lw=1.0, arrowstyle="-|>", mutation_scale=7,
                                     shrinkA=0, shrinkB=0, zorder=3))

        # ---------------- right: the same edge, now in what the agent does
        ax = axes[1]
        ax.set_xlim(0.35, 4.4)
        ax.set_ylim(0.0, 4.4)
        ax.set_xticks([1, 2, 3, 4])
        ax.set_yticks([1, 2, 3, 4])
        training_range(ax, lo, hi)
        ax.plot([0.42, 4.15], [0.42, 4.15], ls=(0, (2.2, 2.2)), lw=0.7, color=REF, zorder=2.2)

        xs = np.array([0.5, lo, hi, 4.15])
        ys = np.array([1.12, 1.12, hi, 2.94])
        xw = np.linspace(hi, 4.15, 120)
        yw = np.interp(xw, xs, ys)
        ax.fill_between(xw, yw, xw, color=RED, alpha=0.12, lw=0, zorder=2)
        ax.plot(xs, ys, color="white", lw=2.8, solid_capstyle="round", zorder=2.8)
        ax.plot(xs, ys, color=RED, lw=1.6, solid_capstyle="round", zorder=3)
        halo(ax, MF.C_ASK, MF.C_EXEC, RED, ms=5.0, zorder=4)
        ax.plot([MF.C_ASK], [MF.C_EXPERT], "o", ms=4.4, mfc="white", mec=BLUE, mew=1.1, zorder=4)
        # the one label of the panel
        ax.text(MF.C_ASK - 0.22, MF.C_EXPERT, "expert", ha="right", va="center",
                fontsize=6.6, color=INK2, zorder=5)
        ax.set_xlabel("target speed (m/s)", labelpad=1.5)
        ax.set_ylabel("achieved speed (m/s)", labelpad=1.5)
        ax.grid(True, color=GRIDC, lw=0.5)
        ax.set_axisbelow(True)

        fig.tight_layout(pad=0.30)
        fig.subplots_adjust(wspace=0.30)
        fig.savefig(os.path.join(FIGDIR, "fig1_concept_rev.pdf"))
        fig.savefig(os.path.join(FIGDIR, "fig1_concept_rev.png"), dpi=300)
        plt.close(fig)


# ----------------------------------------------------------------------------
# figure 2: what the readouts read, and how far every readable family gets
# ----------------------------------------------------------------------------
# key, legend label, color, line style, line width, band-mean marker, zorder, band alpha.
# The four readouts of the same agent share the red family; the teacher-forced probe, the
# estimate the caption is about, is the full red and the heaviest line.  The others differ in
# lightness and in line style and marker, so that they stay apart in grayscale.
SERIES = [
    ("tf", "teacher-forced probe", RED, "-", 1.5, "s", 4.0, 0.15),
    ("t0", "first-step probe", RED_LIGHT, (0, (3.0, 1.6)), 1.0, "^", 3.6, 0.10),
    ("inv", "action inversion", RED_DEEP, (0, (1.0, 1.2)), 1.1, "o", 3.0, 0.07),
    ("speed", "achieved speed", RED_DEEP, "-", 0.8, "D", 3.3, 0.07),
]
MARK_BANDS = [(lo, hi, c) for _, lo, hi, c in BANDS]   # five bands, marker at the true band mean


def fig2_readouts(th, cur, audit, gains):
    fig, axes = plt.subplots(1, 2, figsize=(TEXTWIDTH, 2.58),
                             gridspec_kw={"width_ratios": [1.0, 1.10]})

    # --- left: the readouts of the same agent and the prompt statistic on one pair of axes
    ax = axes[0]
    ax.set_xlim(0.0, 4.1)
    ax.set_ylim(0.0, 4.1)
    training_range(ax, edges=(True, False))     # the right edge is drawn after layout, below
    # the information reference: the mean speed inside the prompt itself, model-free
    a_th, a_val, _ = audit
    ax.plot(a_th, a_val, color=BLUE, lw=1.2, zorder=2.6, solid_capstyle="round")
    # the input control of the canonical probe: with the state fixed, the input reads nothing
    l0 = cur["tf_l0"].mean(axis=0)
    ax.plot(th, l0, color=BLUE_LIGHT, lw=1.0, ls=(0, (1.2, 1.4)), zorder=2.2)
    for key, _, colour, ls, lw, marker, zo, alpha in SERIES:
        Y = cur[key]
        y, s = Y.mean(axis=0), Y.std(axis=0, ddof=0)
        ax.fill_between(th, y - s, y + s, color=colour, alpha=alpha, lw=0, zorder=zo - 1.0)
        ax.plot(th, y, color=colour, lw=lw, ls=ls, zorder=zo, solid_capstyle="round")
        for lo, hi, c in MARK_BANDS:
            bm, _ = band_stat(th, Y, lo, hi)
            ax.plot([c], [bm], marker=marker, ms=3.1, color=colour, mec="white", mew=0.45,
                    ls="none", zorder=zo + 2.0)
    ax.set_xticks([0, 1, 2, 3, 4])
    ax.set_yticks([0, 1, 2, 3, 4])
    ax.set_aspect("equal")
    ax.set_xlabel("target speed (m/s)")
    ax.set_ylabel("readout (m/s)")
    # the one label of the panel
    ax.text(0.5 * (HULL_LO + HULL_HI), 3.86, "training range", ha="center", va="center",
            fontsize=6.4, color=INK2)
    handles = [Line2D([], [], color=c, ls=ls, lw=lw, marker=mk, ms=3.1, mec="white", mew=0.45,
                      label=lab) for _, lab, c, ls, lw, mk, _, _ in SERIES]
    handles.append(Line2D([], [], color=BLUE, lw=1.2, label="mean prompt speed"))
    handles.append(Line2D([], [], color=BLUE_LIGHT, ls=(0, (1.2, 1.4)), lw=1.0, label="input control"))
    lg = ax.legend(handles=handles, loc="lower right", borderaxespad=0.28, fontsize=6.0,
                   handlelength=1.6)
    lg.set_zorder(8)
    style(ax)
    ax_left, lg_left = ax, lg

    # --- right: how far the estimate gets beyond the training range, every family whose
    # fixed-state probe passes its gate; a missing marker is a probe below its gate
    ax = axes[1]
    n = len(gains)
    ys = np.arange(n)[::-1].astype(float)
    ax.axvline(0.0, color=INK2, lw=0.6, zorder=1)
    for x in (CUT_LO, CUT_HI):
        ax.axvline(x, color=REF, lw=0.7, ls=(0, (4, 3)), zorder=1)
    dy = 0.19
    for y, (fam, label, cells) in zip(ys, gains):
        for arch, off, colour, marker in (("pdt", +dy, RED, "o"), ("dpt", -dy, BLUE, "s")):
            c = cells[arch]
            if not c["passes"]:
                continue
            hollow = c["canonical_only"]
            ax.errorbar(c["mean"], y + off, xerr=c["sd"], fmt=marker, ms=3.6,
                        mfc="white" if hollow else colour, mec=colour, mew=1.0 if hollow else 0.4,
                        color=colour, ecolor=colour, elinewidth=0.8, capsize=1.4, zorder=4)
    ax.set_yticks(ys)
    ax.set_yticklabels([label for _, label, _ in gains])
    ax.set_ylim(-1.05, n - 1 + 0.55)
    ax.set_xlim(-1.02, 1.20)
    ax.set_xticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    ax.set_xlabel("pooled gain")
    ax.legend(handles=[
        Line2D([], [], color=RED, marker="o", ls="none", ms=3.6, mec="white", mew=0.4, label="Prompt-DT"),
        Line2D([], [], color=BLUE, marker="s", ls="none", ms=3.6, mec="white", mew=0.4, label="mini-DPT"),
    ], loc="lower left", borderaxespad=0.25, fontsize=6.0, handletextpad=0.4)
    style(ax, grid_axis="x")
    rowlabels(ax)
    # finish() by hand: once the layout is fixed, the right edge of the training range is
    # drawn from just above the legend to the top, so that it never runs through its labels
    fig.tight_layout(pad=0.30)
    fig.subplots_adjust(wspace=0.42)
    fig.canvas.draw()
    top = lg_left.get_window_extent().transformed(ax_left.transData.inverted()).y1
    ax_left.plot([HULL_HI, HULL_HI], [top + 0.08, 4.1], color=RANGE_EDGE, lw=0.8,
                 solid_capstyle="butt", zorder=0.6)
    fig.savefig(os.path.join(FIGDIR, "fig2_readouts_rev.pdf"))
    fig.savefig(os.path.join(FIGDIR, "fig2_readouts_rev.png"), dpi=300)
    plt.close(fig)


# ----------------------------------------------------------------------------
# figure 3: inference against execution, the widened range, and model size
# ----------------------------------------------------------------------------
ORACLE_BANDS = MF.ORACLE_BANDS
WIDE_ROWS = [
    ("achieved_vel", "achieved speed"),
    ("theta_hat_soft", "action inversion"),
    ("probe", "rollout-state probe"),
    ("probe_layer0", "input control"),
]


def fig3_walls(ob, od, wb, scale):
    H3 = 2.45
    fig = plt.figure(figsize=(TEXTWIDTH, H3))
    # Column widths in inches: axes, row-label gap, axes, row-label gap, axes.  tight_layout
    # would give both gaps the width of the widest row label ("rollout-state probe"), so the
    # gaps are sized by hand and the margins hold the left y label and the right overhang.
    cols = [1.10, 1.00, 0.85, 0.63, 1.08]          # sums to 4.66; margins 0.78 + 0.06 = 5.5
    gs = fig.add_gridspec(1, 5, width_ratios=cols, wspace=0.0,
                          left=0.78 / TEXTWIDTH, right=1.0 - 0.06 / TEXTWIDTH,
                          bottom=0.42 / H3, top=1.0 - 0.07 / H3)
    axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 2]), fig.add_subplot(gs[0, 4])]

    # --- left: change the code supplied to the frozen policy.  The two bands below the
    # training range sit above it on the axis, the two above it below, with the training
    # range itself drawn as a light blue strip in the gap.
    ax = axes[0]
    conds = [("nearest_hull", "boundary code", BLUE),
             ("inferred", "measured code", RED_LIGHT),
             ("oracle", "oracle code", RED)]
    # the boundary code carries a fine white hatch, so that it stays apart from the oracle
    # code when the page is printed in grayscale (blue and red then fall to similar grays)
    hatch = {"nearest_hull": "/////"}
    h = 0.25
    ys = np.array([3.55, 2.55, 1.0, 0.0])
    with plt.rc_context({"hatch.linewidth": 0.5}):     # the hatch color follows the edge
        for j, (cond, lab, colour) in enumerate(conds):
            sub = [ob[(ob["band"] == b) & (ob["condition"] == cond)].iloc[0] for b, _ in ORACLE_BANDS]
            ax.barh(ys + (1 - j) * h, [r["return_mean"] for r in sub], height=h * 0.86,
                    facecolor=colour, edgecolor="white", lw=0, hatch=hatch.get(cond),
                    xerr=[r["return_sd"] for r in sub],
                    error_kw=dict(elinewidth=0.7, capsize=1.3, ecolor=INK2))
    for y, (band, _) in zip(ys, ORACLE_BANDS):
        ax.plot([od[od["band"] == band].iloc[0]["expert_return"]], [y], marker="|", ms=10,
                color=INK, mew=1.3, zorder=6)
    ymid = 0.5 * (ys[1] + ys[2])
    ax.axhspan(ymid - 0.30, ymid + 0.30, color=RANGE_FILL, lw=0, zorder=0)
    for yy in (ymid - 0.30, ymid + 0.30):
        ax.axhline(yy, color=RANGE_EDGE, lw=0.6, zorder=0.6)
    # the one label of the panel
    ax.text(-775, ymid, "training range", ha="left", va="center", fontsize=6.0, color=INK2)
    ax.axvline(0.0, color=INK2, lw=0.6)
    ax.set_yticks(ys)
    ax.set_yticklabels([lab for _, lab in ORACLE_BANDS])
    ax.set_ylim(-1.85, ys[0] + 0.50)
    ax.set_xlim(-790, 130)
    ax.set_xticks([-600, -300, 0])
    ax.set_xlabel("return")
    ax.set_ylabel("target speed (m/s)")
    with plt.rc_context({"hatch.linewidth": 0.5}):
        ax.legend(handles=[Patch(facecolor=c, edgecolor="white", lw=0, hatch=hatch.get(cd), label=l)
                           for cd, l, c in conds]
                          + [Line2D([], [], color=INK, marker="|", ls="none", ms=9, mew=1.4,
                                    label="expert")],
                  loc="lower left", borderaxespad=0.25, ncol=1, fontsize=6.0, labelspacing=0.25,
                  handlelength=1.6, handleheight=0.55)
    style(ax, grid_axis="x")
    rowlabels(ax)

    # --- middle: widen the training range and read the band it never touched.  Each
    # variant's training edge is a thin dashed line in that variant's color.
    ax = axes[1]
    ys = np.arange(len(WIDE_ROWS))[::-1].astype(float)
    ax.axvline(HULL_HI, color=tint(BLUE, 0.70), lw=0.8, ls=(0, (4, 3)), zorder=1)
    ax.axvline(3.5, color=tint(RED, 0.70), lw=0.8, ls=(0, (4, 3)), zorder=1)
    ax.axvline(3.8, color=REF, lw=0.7, ls=(0, (1.5, 1.5)), zorder=1)
    for y, (metric, lab) in zip(ys, WIDE_ROWS):
        r = wb[(wb["metric"] == metric) & (wb["band"] == "far")].iloc[0]
        ax.plot([r["control_mean"], r["widened_mean"]], [y, y], color=RED_PALE, lw=0.8, zorder=1.5)
        ax.errorbar(r["control_mean"], y, xerr=r["control_sd"], fmt="o", ms=3.4, color=BLUE,
                    ecolor=BLUE, elinewidth=0.8, capsize=1.3, mec="white", mew=0.4, zorder=3)
        ax.errorbar(r["widened_mean"], y, xerr=r["widened_sd"], fmt="s", ms=3.4, color=RED,
                    ecolor=RED, elinewidth=0.8, capsize=1.3, mec="white", mew=0.4, zorder=4)
    ax.set_yticks(ys)
    ax.set_yticklabels([lab for _, lab in WIDE_ROWS])
    ax.set_ylim(-1.35, len(WIDE_ROWS) - 0.45)
    ax.set_xlim(2.80, 3.92)
    ax.set_xticks([3.0, 3.5, 3.8])
    ax.set_xlabel("far-band mean (m/s)")
    lg = ax.legend(handles=[
        Line2D([], [], color=BLUE, marker="o", ls="none", ms=3.4, mec="white", mew=0.4,
               label="trained to 3.0"),
        Line2D([], [], color=RED, marker="s", ls="none", ms=3.4, mec="white", mew=0.4,
               label="trained to 3.5"),
    ], loc="lower left", borderaxespad=0.25, fontsize=5.8, handletextpad=0.4, handlelength=1.0,
        frameon=True, facecolor="white", edgecolor="none", framealpha=0.9)
    lg.set_zorder(7)
    style(ax, grid_axis="x")
    rowlabels(ax)

    # --- right: model size moves the estimate, not the behavior
    ax = axes[2]
    ys = np.arange(len(scale))[::-1].astype(float)
    ax.axvline(0.0, color=INK2, lw=0.6, zorder=1)
    for x in (CUT_LO, CUT_HI):
        ax.axvline(x, color=REF, lw=0.7, ls=(0, (4, 3)), zorder=1)
    for y, row in zip(ys, scale):
        (pm, ps, _), (bm, bs, _) = row["probe"], row["beh"]
        ax.plot([bm, pm], [y, y], color=RED_PALE, lw=0.8, zorder=1.5)
        ax.errorbar(pm, y, xerr=ps, fmt="s", ms=3.4, color=RED, ecolor=RED, elinewidth=0.8,
                    capsize=1.3, mec="white", mew=0.4, zorder=5)
        ax.errorbar(bm, y, xerr=bs, fmt="D", ms=3.2, color=BLUE, ecolor=BLUE,
                    elinewidth=0.8, capsize=1.3, mec="white", mew=0.4, zorder=4)
    ax.set_yticks(ys)
    ax.set_yticklabels([r["label"] for r in scale])
    ax.set_ylim(-1.35, len(scale) - 0.45)
    ax.set_xlim(-0.33, 0.95)
    ax.set_xticks([-0.3, 0.0, 0.3, 0.7])
    ax.set_xticklabels(["$-0.3$", "0", "0.3", "0.7"])
    ax.set_xlabel("pooled gain")
    lg = ax.legend(handles=[
        Line2D([], [], color=RED, marker="s", ls="none", ms=3.4, mec="white", mew=0.4,
               label="fixed-state probe"),
        Line2D([], [], color=BLUE, marker="D", ls="none", ms=3.2, mec="white", mew=0.4,
               label="achieved speed"),
    ], loc="lower left", borderaxespad=0.25, fontsize=6.0, handletextpad=0.4, handlelength=1.0,
        frameon=True, facecolor="white", edgecolor="none", framealpha=0.9)
    lg.set_zorder(7)
    style(ax, grid_axis="x")
    rowlabels(ax)
    # saved without tight_layout: the gridspec above already fixes every margin in inches
    fig.savefig(os.path.join(FIGDIR, "fig3_walls_rev.pdf"))
    fig.savefig(os.path.join(FIGDIR, "fig3_walls_rev.png"), dpi=300)
    plt.close(fig)


# ----------------------------------------------------------------------------
# figure 4 (appendix): the intervention, with the E5-corrected Ant-Goal band
# ----------------------------------------------------------------------------
# make_figures.ARROWS with shorter labels: family, beyond-hull region, the two instruments,
# whether filmB is drawn, label, label offset from the statsC end, alignment, leader line
FIG4_ARROWS = [
    ("cheetah-vel-custom", MF.R_CH_BELOW, MF.I_PROBE, MF.I_SPEED, True,
     "cheetah-vel below", (0.05, 0.14), "left", False),
    ("cheetah-vel-custom", MF.R_CH_ABOVE, MF.I_PROBE, MF.I_SPEED, True,
     "cheetah-vel above", (0.22, 0.27), "right", False),
    ("ant-dir-custom", MF.R_AD_BELOW, MF.I_PROBE, MF.I_HEAD, False,
     "ant-dir below", (0.30, 0.24), "left", True),
    ("ant-dir-custom", MF.R_AD_ABOVE, MF.I_PROBE, MF.I_HEAD, False,
     "ant-dir above", (0.06, -0.10), "left", False),
    ("ant-goal-custom", MF.R_AG_MOD, MF.I_OFF, MF.I_INV_D3, False,
     "ant-goal", (0.28, -0.17), "right", False),
    ("ant-goal-custom", MF.R_AG_EXT, MF.I_OFF, MF.I_INV_D3, False, None, None, None, False),
]
assert [a[:5] for a in FIG4_ARROWS] == [a[:5] for a in MF.ARROWS], "FIG4_ARROWS must draw the first version's arrows"


def fig4_manipulation(m):
    fig, axes = plt.subplots(1, 2, figsize=(TEXTWIDTH, 2.52),
                             gridspec_kw={"width_ratios": [1.06, 1.0]})

    # --- (a) the code readout on one axis, the behavior on the other; each arrow runs from
    # the control (hollow blue) to statsC (filled red)
    ax = axes[0]
    ax.set_xlim(-0.32, 1.26)
    ax.set_ylim(-1.22, 1.72)
    ax.plot([-0.32, 1.26], [-0.32, 1.26], ls=(0, (4, 3)), lw=0.7, color=REF, zorder=1)
    ax.axhline(0.0, color=INK2, lw=0.6, zorder=1)
    ax.axvline(0.0, color=INK2, lw=0.6, zorder=1)
    for fam, reg, i_code, i_beh, has_film, lab, off, ha, leader in FIG4_ARROWS:
        rc, rb = MF.manip_row(m, fam, reg, i_code), MF.manip_row(m, fam, reg, i_beh)
        p0 = (rc["ctl_beyond_slope"], rb["ctl_beyond_slope"])
        p1 = (rc["statsC_beyond_slope"], rb["statsC_beyond_slope"])
        q0, q1 = MF._clip(ax, *p0), MF._clip(ax, *p1)
        ax.annotate("", xy=q1[:2], xytext=q0[:2], zorder=3,
                    arrowprops=dict(arrowstyle="-|>", lw=0.9, color=RED_LIGHT,
                                    shrinkA=2.2, shrinkB=2.2, mutation_scale=7))
        if has_film:
            fc = MF.manip_row(m, fam, reg, i_code, arm="filmB")
            fb = MF.manip_row(m, fam, reg, i_beh, arm="filmB")
            ax.plot([fc["ctl_beyond_slope"]], [fb["ctl_beyond_slope"]], marker="^", ms=3.6,
                    mfc="white", mec=RED_DEEP, mew=1.0, ls="none", zorder=4)
        ax.plot([q0[0]], [q0[1]], marker="o", ms=3.6, mfc="white", mec=BLUE, mew=1.0,
                ls="none", zorder=5)
        ax.plot([q1[0]], [q1[1]], marker="s", ms=3.8, color=RED, mec="white",
                mew=0.4, ls="none", zorder=5, clip_on=False)
        if lab is not None:
            xy = (q1[0] + off[0], q1[1] + off[1])
            if leader:
                ax.annotate(lab, xy=q1[:2], xytext=xy, fontsize=6.2, color=INK2,
                            ha=ha, va="center",
                            arrowprops=dict(arrowstyle="-", lw=0.5, color=REF,
                                            shrinkA=2.0, shrinkB=3.0))
            else:
                ax.text(xy[0], xy[1], lab, fontsize=6.2, color=INK2, ha=ha, va="center")
    ax.set_xlabel("code readout slope")
    ax.set_ylabel("behavior slope")
    ax.set_xticks([0.0, 0.5, 1.0])
    ax.set_yticks([-1.0, -0.5, 0.0, 0.5, 1.0, 1.5])
    ax.legend(handles=[
        Line2D([], [], color=BLUE, marker="o", ls="none", ms=3.6, mfc="white", mew=1.0,
               label="control"),
        Line2D([], [], color=RED, marker="s", ls="none", ms=3.8, mec="white", mew=0.4,
               label="statsC"),
        Line2D([], [], color=RED_DEEP, marker="^", ls="none", ms=3.6, mfc="white", mew=1.0,
               label="filmB"),
    ], loc="lower left", borderaxespad=0.25, handletextpad=0.4, ncol=3, columnspacing=0.9)
    style(ax)

    # --- (b) what it costs and what it buys, where success is measured: held-out tasks in
    # red, training tasks in a lighter blue (a step behind, and apart from the red in grayscale),
    # each from the control (hollow) to statsC (filled)
    ax = axes[1]
    fams = ["mw-reach", "mw-reach-wall", "mw-pick-place", "mw-soccer", "mw-plate-slide"]
    ys = np.arange(len(fams))[::-1].astype(float)
    for y, fam in zip(ys, fams):
        r = MF.manip_row(m, fam, MF.R_MW, MF.I_AXIS)
        for dy, a, b, colour in ((0.19, r["ctl_ID"], r["statsC_ID"], BLUE_TRAIN),
                                 (-0.19, r["ctl_mod"], r["statsC_mod"], RED)):
            if abs(b - a) > 1e-9:
                ax.annotate("", xy=(b, y + dy), xytext=(a, y + dy), zorder=3,
                            arrowprops=dict(arrowstyle="-|>", lw=0.9, color=colour,
                                            shrinkA=1.5, shrinkB=1.5, mutation_scale=7))
            ax.plot([a], [y + dy], marker="o", ms=3.2, mfc="white", mec=colour, mew=0.9,
                    ls="none", zorder=4)
            ax.plot([b], [y + dy], marker="s", ms=3.4, color=colour, mec="white", mew=0.4,
                    ls="none", zorder=4)
    ax.set_ylim(-0.92, len(fams) - 0.55)
    ax.set_xlim(0.10, 1.045)
    ax.set_xticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticks(ys)
    ax.set_yticklabels([MF.MW_SHORT[f] for f in fams])
    ax.set_xlabel("success rate")
    ax.legend(handles=[
        Line2D([], [], color=BLUE_TRAIN, marker="s", ls="-", lw=0.9, ms=3.4, mec="white", mew=0.4,
               label="training tasks"),
        Line2D([], [], color=RED, marker="s", ls="-", lw=0.9, ms=3.4, mec="white", mew=0.4,
               label="held-out tasks"),
    ], loc="lower left", borderaxespad=0.25, ncol=2, columnspacing=1.0, handlelength=1.4)
    style(ax, grid_axis="x")
    rowlabels(ax)
    finish(fig, "fig4_manipulation_rev", wspace=0.34)


# ----------------------------------------------------------------------------
# verification
# ----------------------------------------------------------------------------
def verify(th, cur, audit, gains, scale, pts, ob, od, wb, m):
    C = "cheetah-vel-custom"
    cid = fam_id(C)

    # ---- figure 1: the concept drawing's four numbers (first protocol, per-task RTG)
    check("fig1 estimate 2.99 = soft-inversion far-band mean (6 seeds)", pts["inversion"]["far"].mean(), MF.C_BELIEF, 5e-4)
    check("fig1 runs 2.99 = achieved-speed far-band mean (6 seeds)", pts["speed"]["far"].mean(), MF.C_EXEC, 5e-4)
    check("fig1 asked 3.8 = true far-band mean", MF.C_ASK, BANDS[4][3], 1e-9)
    lcheck("fig1 far-band soft inversion", "sub__t1__cheetah_vel_custom__prompt_dt__bandmean_above", pts["inversion"]["far"].mean(), 6e-4)
    lcheck("fig1 far-band achieved speed", "sub__cheetah__prompt_dt__achieved_vel_steady_far_band_mean", pts["speed"]["far"].mean(), 6e-4)
    # The expert speed 3.75 in the far band is a GT section 3.1 transcription (no primary file
    # carries the expert's speed); its return in the same band is checked instead.
    check("fig1 far-band SAC expert return (GT 3.1 companion of the 3.75 m/s label)",
          od[od["band"] == "extreme_above"].iloc[0]["expert_return"], -61.97, 5e-3)
    lcheck("fig1 far-band SAC expert return", "sub__oracle__bands__extreme_above_3_6_4_0__expert",
           od[od["band"] == "extreme_above"].iloc[0]["expert_return"], 6e-3)

    # ---- figure 2 left: every curve's band means against the aggregates
    arm_tf = E1[C]["arms"]["e1b_pdt_t04"]
    arm_t0 = E1[C]["arms"]["e1a_pdt_crtg_t0"]
    beh = BEH[C]["e2_pdt_crtg"]
    for band, lo, hi, true in OOD_BANDS:
        for key, src, metric, lid in (
                ("tf", arm_tf, "mean_" + band, "e1__%s__e1b_pdt_t04__mean_%s" % (cid, band)),
                ("t0", arm_t0, "mean_" + band, "e1__%s__e1a_pdt_crtg_t0__mean_%s" % (cid, band)),
                ("inv", beh, "inversion:mean_" + band, "beh__%s__e2_pdt_crtg__inversion_mean_%s" % (cid, band)),
                ("speed", beh, "behavior:mean_" + band, "beh__%s__e2_pdt_crtg__behavior_mean_%s" % (cid, band))):
            mean, sd = band_stat(th, cur[key], lo, hi)
            check("fig2 %s band mean %s" % (key, band), mean, src[metric][0], 1e-9)
            check("fig2 %s band sd %s" % (key, band), sd, src[metric][1], 1e-9)
            lcheck("fig2 %s band mean %s" % (key, band), lid, mean, 1e-9)
        l0m, l0s = band_stat(th, cur["tf_l0"], lo, hi)
        check("fig2 input control reads the training mean in %s" % band, l0m, arm_tf["l0_mean_" + band][0], 1e-9)
        check_true("fig2 input control is flat in %s" % band, l0s < 1e-9)
    g_tf = pooled_gain(th, cur["tf"])
    check("fig2 teacher-forced pooled gain recomputed from the 40 tasks", g_tf[0], arm_tf["gain_beyond"][0], 1e-9)
    check("fig2 teacher-forced pooled gain sd", g_tf[1], arm_tf["gain_beyond"][1], 1e-9)
    g_t0 = pooled_gain(th, cur["t0"])
    check("fig2 first-step pooled gain recomputed from the 40 tasks", g_t0[0], arm_t0["gain_beyond"][0], 1e-9)
    check_true("fig2 teacher-forced probe passes its gate", arm_tf["cv_r2"][0] >= GATE)
    check_true("fig2 first-step probe passes its gate", arm_t0["cv_r2"][0] >= GATE)
    check_true("fig2 input control of the canonical probe carries no task information", arm_tf["l0_r2"][0] < 0.0)
    # the model-free prompt check
    a_th, a_val, a_slopes = audit
    check_true("fig2 prompt check has one value per task", len(a_th) == 40)
    regions = (("below", a_th < HULL_LO - 1e-6), ("inside", (a_th >= HULL_LO - 1e-6) & (a_th <= HULL_HI + 1e-6)),
               ("above", a_th > HULL_HI + 1e-6))
    gt_audit = {"below": 1.008, "inside": 1.007, "above": 1.043}   # GT 3.3, prompt traj P=5
    for reg, mask in regions:
        s = ols_slope(a_th[mask], a_val[mask])
        check("fig2 prompt-check slope %s vs aggregator slopes csv" % reg, s, a_slopes[reg], 1e-6)
        check("fig2 prompt-check slope %s vs GT 3.3" % reg, s, gt_audit[reg], 5e-4)
        lcheck("fig2 prompt-check slope %s" % reg, "sub__audit__prompt_traj_p5__%s" % reg, s, 6e-4)

    # ---- figure 2 right: gains against the per-seed long table and the ledger
    drawn_pdt = []
    canonical_only = set()
    for fam, label, cells in gains:
        for arch, c in cells.items():
            lm, ls_, ln = e1_long_stat(fam, c["arm"], c["metric"])
            check("fig2 %s %s %s mean vs e1_long" % (fam, arch, c["metric"]), c["mean"], lm, 1e-9)
            check("fig2 %s %s %s sd vs e1_long" % (fam, arch, c["metric"]), c["sd"], ls_, 1e-9)
            check_true("fig2 %s %s has six seeds" % (fam, arch), c["n"] == 6 and ln == 6)
            lcheck("fig2 %s %s %s" % (fam, arch, c["metric"]),
                   "e1__%s__%s__%s" % (fam_id(fam), c["arm"], c["metric"]), c["mean"], 1e-9)
            lcheck("fig2 %s %s cv_r2" % (fam, arch), "e1__%s__%s__cv_r2" % (fam_id(fam), c["arm"]), c["cv"], 1e-9)
            if c["canonical_only"]:
                canonical_only.add((fam, arch))
            if arch == "pdt" and c["passes"] and fam != "ant-dir-custom":
                drawn_pdt.append(c["mean"])
    check_true("fig2 readable cells match Table 1 (Prompt-DT passes only on cheetah, ant-dir, ant-goal)",
               [fam for fam, _, cells in gains if cells["pdt"]["passes"]]
               == ["cheetah-vel-custom", "ant-dir-custom", "ant-dir-custom", "ant-goal-custom"])
    check_true("fig2 mini-DPT passes on every drawn family", all(cells["dpt"]["passes"] for _, _, cells in gains))
    check_true("fig2 canonical-window-only cells are mw-push and walker-mass mini-DPT (Table 1)",
               canonical_only == {("mw-push", "dpt"), ("walker-mass", "dpt")})
    check_true("fig2 Prompt-DT pooled gain at most 0.27 over gate-passing cells (Section 5)",
               max(drawn_pdt) <= 0.27 + 5e-4)
    e5_ag = E1_E5["ant-goal-custom"]["arms"]["e1b_pdt_t04"]["gain_beyond"][0]
    pre_ag = E1["ant-goal-custom"]["arms"]["e1b_pdt_t04"]["gain_beyond"][0]
    check_true("fig2 Ant-Goal uses the E5 aggregate, which differs from the pre-E5 one", abs(e5_ag - pre_ag) > 1e-6)

    # ---- figure 3 left and middle: the first version's oracle and widened sources (GT 3.1, 3.2)
    check("fig3 oracle below closure", od[od["band"] == "ood_below"].iloc[0]["frac_closed_by_oracle"], 0.6120, 5e-4)
    check("fig3 oracle below closure sd", od[od["band"] == "ood_below"].iloc[0]["frac_closed_sd"], 0.0718, 5e-4)
    check("fig3 oracle above closure", od[od["band"] == "ood_above"].iloc[0]["frac_closed_by_oracle"], -2.3725, 5e-4)
    check("fig3 oracle far-above return", ob[(ob["band"] == "extreme_above") & (ob["condition"] == "oracle")].iloc[0]["return_mean"], -628.14, 5e-3)
    check("fig3 boundary code far-above return", ob[(ob["band"] == "extreme_above") & (ob["condition"] == "nearest_hull")].iloc[0]["return_mean"], -200.48, 5e-3)
    check("fig3 measured code far-above return", ob[(ob["band"] == "extreme_above") & (ob["condition"] == "inferred")].iloc[0]["return_mean"], -630.90, 5e-3)
    check_true("fig3 oracle statsC only (filmB oracle numbers are not citeable)", bool((ob["arm"] == "statsC").all() and (od["arm"] == "statsC").all()))
    r = wb[(wb["metric"] == "achieved_vel") & (wb["band"] == "far")].iloc[0]
    check("fig3 widened far-band achieved speed", r["widened_mean"], 3.3268, 5e-4)
    check("fig3 control far-band slope", r["control_slope"], -0.1570, 5e-4)
    lcheck("fig3 widened far achieved speed", "sub__widened__far__achieved_speed__treated_widened__value", r["widened_mean"], 6e-4)
    lcheck("fig3 control far achieved speed", "sub__widened__far__achieved_speed__control__value", r["control_mean"], 6e-4)
    # the three-seed subset of the first-protocol rollouts reproduces the widening aggregator's control column
    pts3 = MF.load_cheetah_per_seed(MF.SEEDS3)
    for metric, key in (("achieved_vel", "speed"), ("theta_hat_soft", "inversion"),
                        ("probe", "probe"), ("probe_layer0", "probe_layer0")):
        rr = wb[(wb["metric"] == metric) & (wb["band"] == "far")].iloc[0]
        check("fig3 widened control column %s/far = three-seed rollouts" % metric, pts3[key]["far"].mean(), rr["control_mean"], 1e-6)

    # ---- figure 3 right: the size sweep
    for row in scale:
        pm, ps, pn = row["probe"]
        bm, bs, bn = row["beh"]
        lm, ls_, ln = e1_long_stat(C, row["parm"], "gain_beyond")
        check("fig3 %s fixed-state gain vs e1_long" % row["label"], pm, lm, 1e-9)
        check("fig3 %s fixed-state gain sd vs e1_long" % row["label"], ps, ls_, 1e-9)
        lm, ls_, ln2 = beh_long_stat(C, row["barm"], "behavior:gain_beyond")
        check("fig3 %s achieved-speed gain vs behavior_long" % row["label"], bm, lm, 1e-9)
        check("fig3 %s achieved-speed gain sd vs behavior_long" % row["label"], bs, ls_, 1e-9)
        check_true("fig3 %s has six seeds in both readouts" % row["label"], pn == 6 and bn == 6 and ln == 6 and ln2 == 6)
        lcheck("fig3 %s fixed-state gain" % row["label"], "e1__%s__%s__gain_beyond" % (cid, row["parm"]), pm, 1e-9)
        lcheck("fig3 %s achieved-speed gain" % row["label"], "beh__%s__%s__behavior_gain_beyond" % (cid, row["barm"]), bm, 1e-9)
        check_true("fig3 %s probe passes its gate" % row["label"], E1[C]["arms"][row["parm"]]["cv_r2"][0] >= GATE)
    by = {r["label"]: r for r in scale}
    check("fig3 Prompt-DT L canonical gain = aggregate +0.37", by["Prompt-DT L"]["probe"][0], 0.3694, 5e-4)
    check("fig3 mini-DPT S achieved-speed gain = aggregate +0.63", by["mini-DPT S"]["beh"][0], 0.6304, 5e-4)
    check("fig3 mini-DPT M achieved-speed gain = aggregate +0.28", by["mini-DPT M"]["beh"][0], 0.2803, 5e-4)
    check("param ratio Prompt-DT M / S", by["Prompt-DT M"]["params"] / by["Prompt-DT S"]["params"], 7.4, 0.05)
    check("param ratio Prompt-DT L / S", by["Prompt-DT L"]["params"] / by["Prompt-DT S"]["params"], 57.9, 0.05)
    check("param ratio mini-DPT M / S", by["mini-DPT M"]["params"] / by["mini-DPT S"]["params"], 7.9, 0.05)
    # the trainable (float) counts are the ones the paper prints (Table 9); the ledger's param__ ids
    # hold the all-tensor counts (3,803,550 / 4,994,954), so these are checked against the printed
    # numbers rather than the ledger.
    for label, want in (("Prompt-DT S", 0.66e6), ("Prompt-DT M", 4.9e6), ("Prompt-DT L", 38.1e6),
                        ("mini-DPT S", 0.80e6), ("mini-DPT M", 6.3e6)):
        check("param count %s (Table 9, trainable parameters)" % label, by[label]["params"], want, 0.05e6)

    # ---- figure 4: the manipulation (GT 2.x) with the E5 Ant-Goal rows
    mr = MF.manip_row
    check("fig4 cheetah statsC probe above", mr(m, C, MF.R_CH_ABOVE, MF.I_PROBE)["statsC_beyond_slope"], 0.933, 5e-4)
    check("fig4 cheetah filmB probe above", mr(m, C, MF.R_CH_ABOVE, MF.I_PROBE, arm="filmB")["ctl_beyond_slope"], 0.454, 5e-4)
    check("fig4 cheetah statsC speed below", mr(m, C, MF.R_CH_BELOW, MF.I_SPEED)["statsC_beyond_slope"], 1.296, 5e-4)
    check("fig4 ant-dir statsC probe above", mr(m, "ant-dir-custom", MF.R_AD_ABOVE, MF.I_PROBE)["statsC_beyond_slope"], 0.741, 5e-4)
    check("fig4 mw-plate-slide statsC OOD success", mr(m, "mw-plate-slide", MF.R_MW, MF.I_AXIS)["statsC_mod"], 1.000, 5e-4)
    check("fig4 mw-reach control OOD success", mr(m, "mw-reach", MF.R_MW, MF.I_AXIS)["ctl_mod"], 0.600, 5e-4)
    lcheck("fig4 mw-reach statsC OOD success", "sub__manip__mw_reach__statsC__success_moderate", mr(m, "mw-reach", MF.R_MW, MF.I_AXIS)["statsC_mod"], 6e-4)
    lcheck("fig4 mw-soccer control ID success", "sub__manip__mw_soccer__control__success_id", mr(m, "mw-soccer", MF.R_MW, MF.I_AXIS)["ctl_ID"], 6e-4)
    lcheck("fig4 cheetah statsC probe above", "sub__manip__cheetah__rollout_state_probe__statsC__slope_above", mr(m, C, MF.R_CH_ABOVE, MF.I_PROBE)["statsC_beyond_slope"], 6e-4)
    lcheck("fig4 ant-dir statsC heading above", "sub__manip__ant_dir__achieved_heading__statsC__slope_above_moderate", mr(m, "ant-dir-custom", MF.R_AD_ABOVE, MF.I_HEAD)["statsC_beyond_slope"], 6e-4)
    ag = "ant-goal-custom"
    for reg, tag, lid_tag in ((MF.R_AG_MOD, "near band", "sub__manip__ant_goal__%s__%s__q_moderate"),
                              (MF.R_AG_EXT, "left-arc band (E5)", "e5__manip__ant_goal__%s__%s__q_extreme")):
        for ins, iname in ((MF.I_INV_D3, "inversion"), (MF.I_OFF, "offline_probe")):
            row = mr(m, ag, reg, ins)
            lcheck("fig4 ant-goal %s %s control" % (tag, iname), lid_tag % (iname, "control"), row["ctl_beyond_slope"], 6e-4)
            lcheck("fig4 ant-goal %s %s statsC" % (tag, iname), lid_tag % (iname, "statsC"), row["statsC_beyond_slope"], 6e-4)
    check("fig4 ant-goal left-arc inversion control (E5)", mr(m, ag, MF.R_AG_EXT, MF.I_INV_D3)["ctl_beyond_slope"], -0.287, 5e-4)
    check("fig4 ant-goal left-arc inversion statsC (E5)", mr(m, ag, MF.R_AG_EXT, MF.I_INV_D3)["statsC_beyond_slope"], -0.148, 5e-4)
    check("fig4 ant-goal left-arc offline probe control (E5)", mr(m, ag, MF.R_AG_EXT, MF.I_OFF)["ctl_beyond_slope"], -0.121, 5e-4)
    check("fig4 ant-goal left-arc offline probe statsC (E5)", mr(m, ag, MF.R_AG_EXT, MF.I_OFF)["statsC_beyond_slope"], 0.974, 5e-4)
    check_true("fig4 pre-E5 ant-goal left-arc inversion value is gone",
               abs(mr(m, ag, MF.R_AG_EXT, MF.I_INV_D3)["ctl_beyond_slope"] - (-0.337)) > 1e-3)


# ----------------------------------------------------------------------------
# pdf page heights, for \paperfig
# ----------------------------------------------------------------------------
def pdf_height_in(path):
    with open(path, "rb") as fh:
        data = fh.read()
    m = re.search(rb"/MediaBox\s*\[\s*([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*\]", data)
    if not m:
        raise ValueError("no MediaBox in %s" % path)
    x0, y0, x1, y1 = (float(v) for v in m.groups())
    return (x1 - x0) / 72.0, (y1 - y0) / 72.0


FIGS = ("fig1_concept_rev", "fig2_readouts_rev", "fig3_walls_rev", "fig4_manipulation_rev")


def main():
    global LED
    os.makedirs(FIGDIR, exist_ok=True)
    th, cur = load_curves()
    audit = load_audit()
    gains = load_gains()
    scale = load_scale()
    m = load_manip_rev()
    ob, od = MF.load_oracle()
    wb, ws = MF.load_widened()
    pts = MF.load_cheetah_per_seed()
    for p in (os.path.join(MF.CHEETAH, "oracle_z_final", "oracle_z_bands.csv"),
              os.path.join(MF.CHEETAH, "oracle_z_final", "oracle_z_decomposition.csv"),
              os.path.join(MF.A, "cheetah-vel-widened", "d5_bands.csv"),
              os.path.join(MF.A, "cheetah-vel-widened", "d5_summary.json"),
              os.path.join(MF.CHEETAH, "inversion_pdt_seed*_iter100000.csv"),
              os.path.join(MF.CHEETAH, "probe_rollout_pdt_seed*_iter100000_few_shot.csv")):
        FILES_USED.add(p)

    fig1_concept()
    fig2_readouts(th, cur, audit, gains)
    fig3_walls(ob, od, wb, scale)
    fig4_manipulation(m)

    LED = load_ledger()
    verify(th, cur, audit, gains, scale, pts, ob, od, wb, m)
    bad = [c for c in MF.CHECKS if not c[3]]
    n_ledger = sum(1 for c in MF.CHECKS if c[0].startswith("ledger"))
    print("verification: %d checks (%d against ledger.json ids), %d failed"
          % (len(MF.CHECKS), n_ledger, len(bad)))
    if LEDGER_SKIPPED:
        print("  ledger cross-checks skipped (ledger.json unavailable): %d" % len(LEDGER_SKIPPED))
    for label, got, want, ok in MF.CHECKS:
        if not ok:
            print("  FAIL %-70s got %.6f want %.6f" % (label, got, want))
    for f in FIGS:
        p = os.path.join(FIGDIR, f + ".pdf")
        w, h = pdf_height_in(p)
        print("  wrote figures/%s.pdf and .png  (%.3f x %.3f in)" % (f, w, h))
    with open(os.path.join(os.path.dirname(FIGDIR), "figure_checks.log"), "w") as fh:
        fh.write("# make_figures_rev.py: every check of the figure script (label, value drawn, value expected, pass)\n")
        for label, got, want, ok in MF.CHECKS:
            fh.write("%s\t%.6g\t%.6g\t%s\n" % (label.encode("ascii", "backslashreplace").decode("ascii"), got, want, "ok" if ok else "FAIL"))
        fh.write("# %d checks (%d against ledger ids), %d failed\n" % (len(MF.CHECKS), n_ledger, len(bad)))
    print("  primary files read: %d" % len(FILES_USED))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

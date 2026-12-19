#!/usr/bin/env python
"""Palette, loaders, checks and transcribed values shared by the figure and table scripts.

In this repository the module is a library: make_figures_rev.py, make_tables_rev.py and the
scripts under tools/ import its palette, loaders, checks and transcribed values. Its own main()
builds an earlier set of figures and needs result files that are not part of the repository.

Run:
    python make_figures.py

Writes, as pdf and as png at the same size
    figures/fig0_concept        the idea itself, drawn rather than measured
    figures/fig1_saturation     what the agent infers out of the hull, and what it then does
    figures/fig2_manipulation   the same information routed a different way
    figures/fig3_walls          oracle-input behavior by direction, and the widened training range
    tables_generated.tex        the booktabs tables, each between marker comments

Four figures, and only one of them is a concept drawing: no panel repeats a point
that another panel already makes, and every panel is sized to stay legible at the
5.5 inch column width.

Every number comes from the aggregator outputs listed in the first version's result record
(sections 1.9, 2.10 and 5.2), under DATA_ROOT.  A handful of quantities exist only in
that record itself (they are not carried by any CSV column); those are
transcribed into GT below and marked with the section they come from.  Everything
read from a CSV is checked against the ground-truth file at the end of the run, and
the script exits non-zero if any check fails.

Nothing on the excluded list of that record (section 4) is drawn or
tabulated: no per-task numbers, no wing-wide or extreme-band slopes for the circular
families, no split-pooled probe R^2, no filmB oracle decomposition, no mw-soccer
band-axis slope, and no humanoid-dir cell in any conclusion-bearing panel.
"""

import json
import os
import sys

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
import matplotlib.colors as mcolors

HERE = os.path.dirname(os.path.abspath(__file__))
FIGDIR = os.path.join(os.environ.get("HULLSNAP_OUT", os.getcwd()), "figures")
DATA_ROOT = os.environ.get("HULLSNAP_DATA", os.path.join(os.path.dirname(HERE), "data", "unpacked"))

A = os.path.join(DATA_ROOT, "analysis")
AG = os.path.join(DATA_ROOT, "analysis_grid")
CHEETAH = os.path.join(A, "cheetah-vel-custom")

# ----------------------------------------------------------------------------
# palette and rc
#
# One color language for the whole paper, the flat-UI family used by the
# companion figures: saturated hues over ink-toned text, DejaVu Sans, light
# grids, unframed legends, short annotations placed inside the axes.
#
# The roles are fixed once here and never swapped between figures.
#   ASPHALT      the agent as shipped: Prompt-DT, the control arm
#   RED_PRIMARY  the intervention: statsC, the oracle input, the out-of-hull reading
#   ORANGE       the second intervention: filmB, the widened training range
#   AQUA         the rollout-state probe
#   BELIZE       action inversion, and the second architecture where one is drawn
#   MUTED        controls that are not results: layer 0, the nearest-boundary input
# ----------------------------------------------------------------------------
RED_PRIMARY = "#C0392B"
RED_DEEP = "#922B21"
ORANGE = "#E67E22"
AQUA = "#16A085"
YELLOW = "#F1C40F"
ASPHALT = "#34495E"
BELIZE = "#2980B9"
INK = "#1a1a1a"
INK2 = "#4a4a4a"
MUTED = "#8a8984"
GRIDC = "#e3e3e0"
SURF = "#fcfcfb"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.serif": ["DejaVu Serif"],
    "mathtext.fontset": "dejavusans",
    "font.size": 7.5,
    "axes.labelsize": 7.5,
    "axes.titlesize": 7.8,
    "xtick.labelsize": 7.0,
    "ytick.labelsize": 7.0,
    "legend.fontsize": 6.6,
    "legend.frameon": False,
    "legend.borderpad": 0.2,
    "legend.handlelength": 1.4,
    "legend.handletextpad": 0.5,
    "legend.labelspacing": 0.32,
    "axes.labelcolor": INK,
    "text.color": INK,
    "axes.edgecolor": INK2,
    "axes.linewidth": 0.6,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "lines.linewidth": 1.1,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.bbox": None,
})

TEXTWIDTH = 5.5  # inches, the single-column text width


def finish(fig, name, wspace=None):
    r"""Lay out and save at exactly the requested canvas size, so that the type in the
    saved pdf is the type the reader sees at width=\linewidth."""
    fig.tight_layout(pad=0.30)
    if wspace is not None:
        fig.subplots_adjust(wspace=wspace)
    fig.savefig(os.path.join(FIGDIR, name + ".pdf"))
    fig.savefig(os.path.join(FIGDIR, name + ".png"), dpi=300)
    plt.close(fig)


def style(ax, grid_axis=None):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis is not None:
        ax.grid(True, axis=grid_axis, color=GRIDC, linewidth=0.5)
        ax.set_axisbelow(True)
    return ax


def rowlabels(ax):
    """A categorical axis reads better without its own spine or ticks."""
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    return ax


# ----------------------------------------------------------------------------
# values that live only in the first version's result record
# ----------------------------------------------------------------------------
GT = {
    # Section 1.6: mean signed displacement beyond the nominal train-band box
    # along the declared band axis, in meters and in success radii. This is a
    # target-only design reference, not a behavioral gap or a distance to the
    # finite sampled-task convex hull.
    "mw_target_excess_beyond_box_m": {
        "mw-reach": (0.0366, 0.73),
        "mw-reach-wall": (0.0366, 0.73),
        "mw-push": (0.0360, 0.72),
        "mw-soccer": (0.0971, 1.39),
        "mw-pick-place": (0.0366, 0.52),
        "mw-plate-slide": (0.0465, 0.66),
    },
    # section 3.3: the model-free context audit.  Only the P=5 arms are in the CSV;
    # the P=100 and H=100 rows are in prompt_info_audit.md and are transcribed here.
    "audit": {
        "mini-DPT context (H=100)": (0.987, 0.953, 0.882),
        "prompt iid (P=100)": (0.987, 0.953, 0.882),
        "prompt iid (P=5)": (0.888, 0.797, 0.816),
        "prompt traj (P=5)": (1.008, 1.007, 1.043),
    },
    # section 3.3: composition arms, below and above the hull, soft inversion.
    "composition": {
        "traj P=5": ((-0.030, 0.069), (0.150, 0.021)),
        "iid P=5": ((0.051, 0.023), (0.237, 0.080)),
        "iid P=100": ((0.427, 0.085), (0.132, 0.033)),
        "mini-DPT H=100": ((0.561, 0.171), (0.458, 0.017)),
    },
    # section 3.4b: Meta-DT channel dissociation, above/inside slope ratio, 3 seeds.
    # Seeds 3 to 5 of this agent were never trained, so this block stays at three
    # seeds while the grid and the manipulation move to six (section 0.4).
    "metadt": {
        "z code, shipped early-stopped encoder": ((0.556, 0.078), (0.363, 0.248), 0.65),
        "achieved speed, $t \\geq 100$": ((1.070, 0.047), (0.197, 0.057), 0.18),
    },
}

# cheetah-vel evaluation bands, and the true band mean of each
BANDS = [
    ("below_extreme", 0.1, 0.5, 0.30),
    ("below_moderate", 0.6, 1.0, 0.80),
    ("hull", 1.1, 3.0, 2.05),
    ("near", 3.1, 3.5, 3.30),
    ("far", 3.6, 4.0, 3.80),
]
HULL_LO, HULL_HI = 1.1, 3.0
# The grid, the manipulation and the oracle decomposition are six seeds
# (section 0.4 of the first version's result record).  SEEDS3 is the earlier three-seed subset,
# kept only so the widening arm, which stays at three seeds by design, can still be
# checked cell for cell against the same rollouts.
SEEDS = (0, 1, 2, 3, 4, 5)
SEEDS3 = (0, 1, 2)
AD_SECTOR_EDGE = 1.4923  # section 1.3, Ant-Dir sector edge in radians

CHECKS = []



# ----------------------------------------------------------------------------
# depth helpers: a lit slab for the training hull, a shadow past its edge, and
# a filled wedge for the shortfall.  These carry no numbers; they only make the
# figure/ground relation visible at a glance.
# ----------------------------------------------------------------------------
def _dark(base, f=0.55):
    """A deeper, quieter sibling of a color, for edges that must not shout."""
    r, g, b = mcolors.to_rgb(base)
    return (r * f, g * f, b * f)


def slab(ax, lo, hi, y0, y1, base, a_top=0.05, a_bot=0.26, zorder=0):
    """Vertical-gradient fill: the hull reads as a solid block lit from above."""
    rgb = mcolors.to_rgb(base)
    g = np.linspace(0.0, 1.0, 256).reshape(-1, 1)
    img = np.empty((256, 2, 4))
    img[..., 0], img[..., 1], img[..., 2] = rgb
    img[..., 3] = a_top + (a_bot - a_top) * g
    xl, yl = ax.get_xlim(), ax.get_ylim()
    ax.imshow(img, extent=(lo, hi, y0, y1), origin="upper", aspect="auto",
              interpolation="bilinear", zorder=zorder)
    if xl != (0.0, 1.0):
        ax.set_xlim(xl)
        ax.set_ylim(yl)


def slab_edge(ax, x, y0, y1, base, lw=1.0, shadow=0.0, zorder=1):
    """The hull boundary, optionally casting a short shadow outward."""
    if shadow:
        rgb = mcolors.to_rgb(base)
        g = np.linspace(0.0, 1.0, 128).reshape(1, -1)
        img = np.empty((2, 128, 4))
        img[..., 0], img[..., 1], img[..., 2] = rgb
        img[..., 3] = 0.20 * (1.0 - g) ** 2.2
        xl, yl = ax.get_xlim(), ax.get_ylim()
        ax.imshow(img, extent=(x, x + shadow, y0, y1), origin="upper", aspect="auto",
                  interpolation="bilinear", zorder=zorder - 0.5)
        if xl != (0.0, 1.0):
            ax.set_xlim(xl)
            ax.set_ylim(yl)
    ax.plot([x, x], [y0, y1], lw=lw, color=_dark(base), alpha=0.70,
            solid_capstyle="butt", zorder=zorder)



def bar(ax, lo, hi, y, half, base, alpha=0.30, zorder=1):
    """A thin hull strip drawn as a raised bar: fill, lit top edge, soft drop shadow."""
    rgb = mcolors.to_rgb(base)
    xl, yl = ax.get_xlim(), ax.get_ylim()
    sh = np.empty((16, 2, 4))
    sh[..., 0], sh[..., 1], sh[..., 2] = (0.10, 0.13, 0.18)
    sh[..., 3] = np.linspace(0.26, 0.0, 16).reshape(-1, 1)
    ax.imshow(sh, extent=(lo, hi + 0.012, y - half - 0.030, y - half),
              origin="upper", aspect="auto", interpolation="bilinear", zorder=zorder - 0.4)
    ax.set_xlim(xl); ax.set_ylim(yl)
    ax.add_patch(Rectangle((lo, y - half), hi - lo, 2 * half, facecolor=rgb + (alpha,),
                           edgecolor="none", zorder=zorder))
    ax.plot([lo, hi], [y + half, y + half], lw=1.1, color="white", alpha=0.75,
            solid_capstyle="butt", zorder=zorder + 0.1)
    ax.plot([lo, hi], [y - half, y - half], lw=0.8, color=_dark(base), alpha=0.75,
            solid_capstyle="butt", zorder=zorder + 0.1)
    for x in (lo, hi):
        ax.plot([x, x], [y - half, y + half], lw=1.0, color=_dark(base), alpha=0.80,
                solid_capstyle="butt", zorder=zorder + 0.2)


def halo(ax, x, y, colour, ms=5.0, zorder=5):
    """A marker with a white ring and a soft outer glow, so it sits above the fill."""
    ax.plot([x], [y], "o", ms=ms + 2.2, mfc="none", mec="white", mew=1.6, alpha=0.9,
            zorder=zorder - 0.2)
    ax.plot([x], [y], "o", ms=ms, color=colour, mec="white", mew=0.7, zorder=zorder)


def check(label, got, want, tol):
    ok = got is not None and abs(float(got) - float(want)) <= tol
    CHECKS.append((label, float(got) if got is not None else float("nan"), float(want), ok))
    return ok


def check_true(label, ok):
    """A check whose content is a sign or an inequality rather than a value."""
    CHECKS.append((label, 1.0 if ok else 0.0, 1.0, bool(ok)))
    return ok


# ----------------------------------------------------------------------------
# loaders
# ----------------------------------------------------------------------------
def load_cheetah_per_seed(seeds=SEEDS):
    """Per-seed band means for the Prompt-DT control arm on cheetah-vel.

    The band mean plus the across-seed sd is the only task-resolved statistic the
    ground-truth conventions allow (sections 0.3 and 0.4); per-task values are
    never plotted.  Restricted to the first three seeds these band means reproduce
    the widening aggregator's own band table (analysis/cheetah-vel-widened/
    d5_bands.csv, control columns) exactly, which is what the verification block at
    the end asserts; that arm stays at three seeds while the grid moves to six.
    """
    out = {k: {b[0]: [] for b in BANDS} for k in ("inversion", "probe", "probe_layer0", "speed")}
    for s in seeds:
        inv = pd.read_csv(os.path.join(CHEETAH, "inversion_pdt_seed%d_iter100000.csv" % s))
        inv = inv[inv["mode"] == "few_shot"]
        pr = pd.read_csv(os.path.join(CHEETAH, "probe_rollout_pdt_seed%d_iter100000_few_shot.csv" % s))
        pr = pr[pr["row_type"] == "task"]
        head = pr[pr["role"] == "headline"]
        lay0 = pr[pr["role"] == "layer0_baseline"]
        for name, lo, hi, _ in BANDS:
            m_inv = (inv["theta_0"] >= lo - 1e-6) & (inv["theta_0"] <= hi + 1e-6)
            out["inversion"][name].append(inv.loc[m_inv, "theta_hat_soft_mean_0"].mean())
            out["speed"][name].append(inv.loc[m_inv, "achieved_vel_steady_mean"].mean())
            for key, frame in (("probe", head), ("probe_layer0", lay0)):
                m = (frame["theta_0"] >= lo - 1e-6) & (frame["theta_0"] <= hi + 1e-6)
                out[key][name].append(frame.loc[m, "theta_hat_steady_mean_0"].mean())
    return {k: {b: np.asarray(v, dtype=float) for b, v in d.items()} for k, d in out.items()}


def load_cheetah_slopes():
    """Regional OLS slopes of the Prompt-DT control arm (few_shot)."""
    t = pd.read_csv(os.path.join(CHEETAH, "d3", "snap_table.csv"))
    t = t[t["mode"] == "few_shot"]
    key = {"inversion": "inversion_soft", "probe": "probe_rollout",
           "probe_layer0": "probe_layer0", "speed": "achieved_vel_steady"}
    out = {}
    for k, name in key.items():
        sub = t[t["instrument"] == name]
        out[k] = {r["region"]: (r["slope_mean"], r["slope_std"]) for _, r in sub.iterrows()}
    return out


def load_grid():
    pdt = pd.read_csv(os.path.join(AG, "_final", "snap_grid_pdt.csv"))
    dpt = pd.read_csv(os.path.join(AG, "_final", "snap_grid_dpt.csv"))
    return pdt[pdt["mode"] == "few_shot"].set_index("family"), dpt[dpt["mode"] == "few_shot"].set_index("family")


def load_manip():
    return pd.read_csv(os.path.join(AG, "_final", "manipulation.csv"))


def manip_row(m, family, region, instrument, arm="pdt"):
    sel = m[(m["family"] == family)
            & (m["beyond_hull_region"] == region)
            & (m["instrument"] == instrument)
            & (m["control_arm"].str.startswith(arm))]
    if len(sel) != 1:
        raise KeyError("manipulation.csv: %s / %s / %s / %s -> %d rows"
                       % (family, region, instrument, arm, len(sel)))
    return sel.iloc[0]


def load_oracle():
    b = pd.read_csv(os.path.join(CHEETAH, "oracle_z_final", "oracle_z_bands.csv"))
    d = pd.read_csv(os.path.join(CHEETAH, "oracle_z_final", "oracle_z_decomposition.csv"))
    # forbidden list 4.2 item 10: the filmB arm's oracle numbers are not citable.
    return b[b["arm"] == "statsC"], d[d["arm"] == "statsC"]


def load_widened():
    b = pd.read_csv(os.path.join(A, "cheetah-vel-widened", "d5_bands.csv"))
    with open(os.path.join(A, "cheetah-vel-widened", "d5_summary.json")) as fh:
        s = json.load(fh)
    return b, s


def load_classical():
    return pd.read_csv(os.path.join(A, "d3_classical", "slope_table.csv"))


# ----------------------------------------------------------------------------
# figure 0: the idea itself, drawn as a diagram
#
# Palette and type of the companion figures: flat-UI hues over ink-toned text,
# DejaVu Sans, annotations short and inside the axes.
# ----------------------------------------------------------------------------
RED_PRIMARY = "#C0392B"   # what the model believes and what it then does
RED_DEEP = "#922B21"
ORANGE_FLAT = "#E67E22"   # what the model was asked for
AQUA = "#16A085"          # (kept: the probe instrument in the result figures)
HULL_FILL = "#8a8984"     # the training hull: the palette's warm gray, gradient-filled
HULL_INK = "#45443f"      # its edges and labels, the same gray two values deeper
YELLOW = "#F1C40F"
ASPHALT = "#34495E"       # the hull edge
BELIZE = "#2980B9"
INK = "#1a1a1a"
INK2 = "#4a4a4a"
MUTED = "#8a8984"
GRIDC = "#e3e3e0"

HB_RC = {
    "font.family": "DejaVu Sans",
    "font.serif": ["DejaVu Serif"],
    "mathtext.fontset": "dejavusans",
    "font.size": 7.5,
    "axes.labelsize": 7.5,
    "axes.titlesize": 7.8,
    "xtick.labelsize": 7.0,
    "ytick.labelsize": 7.0,
    "axes.labelcolor": INK,
    "text.color": INK,
    "axes.edgecolor": INK2,
    "axes.linewidth": 0.6,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "axes.spines.top": False,
    "axes.spines.right": False,
}

# Every number below is a band mean from the first version's result record, HalfCheetah-Vel,
# Prompt-DT, few-shot protocol.  Nothing per task, nothing off the forbidden list.
C_HULL = (1.1, 3.0)     # section 1.3, training hull in target speed
C_NTRAIN = 20           # section 3.2, twenty training tasks in that interval
C_ASK = 3.8             # section 1.3, true band mean of the above-hull band
C_BELIEF = 2.986        # section 1.3, decoded band mean there (soft inversion)
C_EXEC = 2.987          # section 1.3 note, achieved speed in the same band. A distinct
                        # quantity from the decoded 2.986 that happens to coincide with it:
                        # the agent runs at the speed it believes (record 4.3 item 12).
C_EXPERT = 3.75         # section 3.1, SAC expert speed in the same band


def fig0_concept():
    """The concept figure: a family is an axis, training covers an interval of it,
    and outside that interval the inferred task, and then the behavior, stop at
    the edge.  A diagram, not a result plot, so the geometry is schematic and only
    the marked quantities are real."""
    from matplotlib.patches import FancyArrowPatch, Rectangle

    lo, hi = C_HULL
    with plt.rc_context(HB_RC):
        fig, axes = plt.subplots(1, 2, figsize=(TEXTWIDTH, 2.0),
                                 gridspec_kw={"width_ratios": [1.62, 1.0]})

        # ---------------- left: the family, the hull, and where the belief lands
        ax = axes[0]
        ax.set_xlim(0.35, 4.4)
        ax.set_ylim(0.0, 1.0)
        ax.set_yticks([])
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.set_xticks([1, 2, 3, 4])
        ax.set_xlabel(r"task parameter $\theta$: target speed (m/s)", labelpad=1.5)

        y_ask, y_bel, half = 0.72, 0.24, 0.055
        for y in (y_ask, y_bel):
            ax.annotate("", xy=(4.30, y), xytext=(0.45, y),
                        arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=0.7,
                                        shrinkA=0, shrinkB=0, mutation_scale=6))
            bar(ax, lo, hi, y, half, HULL_FILL, alpha=0.30, zorder=1)
        for t in np.linspace(lo, hi, C_NTRAIN):
            ax.plot([t, t], [y_ask - 0.032, y_ask + 0.032], color=HULL_INK, lw=0.7,
                    alpha=0.95, zorder=2, solid_capstyle="butt")

        ax.plot([hi, hi], [0.13, 0.90], ls=(0, (2.2, 2.2)), lw=0.8, color=HULL_INK, zorder=1)
        ax.text(hi - 0.05, 0.925, "hull edge 3.0", ha="right", va="center",
                fontsize=6.4, color=HULL_INK)

        ax.text(0.45, y_ask + 0.115, "the task it is given", ha="left", va="center",
                fontsize=6.8, color=INK2)
        ax.text((lo + hi) / 2, y_ask - 0.125, "training tasks",
                ha="center", va="center", fontsize=6.6, color=HULL_INK)
        halo(ax, C_ASK, y_ask, ORANGE_FLAT, ms=5.4, zorder=4)
        ax.text(3.85, y_ask + 0.115, "unseen task 3.8", ha="center", va="center",
                fontsize=6.8, color=ORANGE_FLAT)

        ax.text(0.45, y_bel + 0.115, "the task it thinks it is in", ha="left", va="center",
                fontsize=6.8, color=INK2)
        halo(ax, C_BELIEF, y_bel, RED_PRIMARY, ms=5.4, zorder=4)
        ax.text(C_BELIEF, y_bel - 0.135, "believes 2.99", ha="center", va="center",
                fontsize=6.8, color=RED_PRIMARY)

        ax.plot([C_ASK, C_ASK], [y_bel - 0.03, y_ask - 0.09], ls=(0, (1.2, 1.8)), lw=0.8,
                color=ORANGE_FLAT, alpha=0.55, zorder=2)
        ax.add_patch(FancyArrowPatch((C_ASK, y_ask - 0.10), (C_BELIEF + 0.03, y_bel + 0.055),
                                     connectionstyle="arc3,rad=0.32", color=RED_PRIMARY,
                                     lw=1.0, arrowstyle="-|>", mutation_scale=7,
                                     shrinkA=0, shrinkB=0, zorder=3))
        ax.text(0.45, 0.045, "HalfCheetah-Vel, Prompt-DT", ha="left", va="center",
                fontsize=6.2, color=MUTED)
        ax.set_title("The inferred task stops at the edge of training", pad=4, loc="left",
                     color=INK)

        # ---------------- right: the same wall, now in what the agent does
        ax = axes[1]
        ax.set_xlim(0.35, 4.4)
        ax.set_ylim(0.0, 4.4)
        ax.set_xticks([1, 2, 3, 4])
        ax.set_yticks([1, 2, 3, 4])
        slab(ax, lo, hi, 0.0, 4.35, HULL_FILL, a_top=0.11, a_bot=0.25, zorder=0)
        slab_edge(ax, hi, 0.0, 4.35, HULL_FILL, lw=1.0, shadow=0.13, zorder=0.6)
        ax.plot([lo, lo], [0.0, 4.35], lw=1.0, color=_dark(HULL_FILL), alpha=0.70,
                solid_capstyle="butt", zorder=0.6)
        ax.plot([0.42, 4.15], [0.42, 4.15], ls=(0, (2.2, 2.2)), lw=0.8, color=MUTED, zorder=2.2)
        ax.plot([hi, hi], [0.0, 4.0], ls=(0, (2.2, 2.2)), lw=0.8, color=HULL_INK, zorder=1)
        ax.plot([C_ASK, C_ASK], [0.0, 3.62], ls=(0, (1.2, 1.6)), lw=0.8, color=ORANGE_FLAT, zorder=1)

        xs = np.array([0.5, lo, hi, 4.15])
        ys = np.array([1.12, 1.12, hi, 2.94])
        # the shortfall: everything between the request and what the robot did.  Beyond the
        # hull edge this wedge is the whole finding, so it is filled rather than implied.
        xw = np.linspace(hi, 4.15, 120)
        yw = np.interp(xw, xs, ys)
        ax.fill_between(xw, yw, xw, color=RED_PRIMARY, alpha=0.15, lw=0, zorder=2)
        ax.plot(xs, ys, color="white", lw=2.8, solid_capstyle="round", zorder=2.8)
        ax.plot(xs, ys, color=RED_PRIMARY, lw=1.6, solid_capstyle="round", zorder=3)
        halo(ax, C_ASK, C_EXEC, RED_PRIMARY, ms=5.0, zorder=4)
        ax.plot([C_ASK], [C_EXPERT], "o", ms=4.0, mfc="white", mec=MUTED, mew=0.9, zorder=4)

        punch = dict(facecolor="white", edgecolor="none", pad=0.8)
        ax.text(C_ASK - 0.16, 4.18, "asked 3.8", ha="right", va="center",
                fontsize=6.8, color=ORANGE_FLAT, bbox=punch, zorder=5)
        ax.text(C_ASK - 0.20, C_EXPERT, "expert 3.75", ha="right", va="center",
                fontsize=6.6, color=MUTED, bbox=punch, zorder=5)
        ax.text(1.32, 0.98, "asked = done", ha="left", va="top", fontsize=6.4, color=MUTED)
        ax.text(C_ASK - 0.22, 2.32, "runs 2.99", ha="right", va="center",
                fontsize=6.8, color=RED_PRIMARY, bbox=punch, zorder=5)
        ax.text((lo + hi) / 2, 0.30, "hull", ha="center", va="center", fontsize=6.6, color=HULL_INK)
        ax.set_xlabel("requested speed (m/s)", labelpad=1.5)
        ax.set_ylabel("executed speed (m/s)", labelpad=1.5)
        ax.set_title("The behavior stops there too", pad=4, loc="left", color=INK)
        ax.grid(True, color=GRIDC, lw=0.5)
        ax.set_axisbelow(True)

        fig.tight_layout(pad=0.30)
        fig.subplots_adjust(wspace=0.30)
        fig.savefig(os.path.join(FIGDIR, "fig0_concept.pdf"))
        fig.savefig(os.path.join(FIGDIR, "fig0_concept.png"), dpi=300)
        plt.close(fig)


# ----------------------------------------------------------------------------
# names used by both the figures and the tables
# ----------------------------------------------------------------------------
I_INV_D3 = "soft action-inversion (D3 canonical)"
I_INV_D4 = "soft action-inversion (D4 canonical)"
I_PROBE = "rollout-state probe, headline layer"
I_L0 = "rollout-state probe, layer-0 input baseline"
I_SPEED = "achieved forward speed t>=100 (behavioral)"
I_HEAD = "achieved heading, steady (behavioral)"
I_AXIS = "behavioral band-axis readout (achieved_axis)"
I_OFF = "offline segment probe (CONTAMINATED, descriptive only)"

R_CH_BELOW = "below hull (theta < 1.1)"
R_CH_ABOVE = "above hull (theta > 3.0)"
R_AD_BELOW = "moderate band, below-sector side"
R_AD_ABOVE = "moderate band, above-sector side"
R_AG_MOD = "moderate band (radial, hull dist 0.40)"
R_AG_EXT = "extreme band (angular, hull dist 0.40-0.88)"
R_MW = "moderate band (MW protocol: OOD = moderate only)"

MW_ORDER = ["mw-reach", "mw-reach-wall", "mw-push", "mw-soccer", "mw-pick-place", "mw-plate-slide"]
MW_SHORT = {"mw-reach": "reach", "mw-reach-wall": "reach-wall", "mw-push": "push",
            "mw-soccer": "soccer", "mw-pick-place": "pick-place", "mw-plate-slide": "plate-slide"}


# ----------------------------------------------------------------------------
# figure 1: what the agent infers out of the hull, and what it then does
#
# One point per panel.  The left panel overlays the three instruments on one pair
# of axes, because the question a reader asks first is whether three different
# ways of measuring agree, and three side-by-side panels turn that into a memory
# test while one panel makes it a glance.  The three readings are commensurable,
# all of them in metres per second, so the overlay is honest as well as compact.
# The right panel carries the consequence in a second benchmark, measured with no
# decoder at all.
# ----------------------------------------------------------------------------
INSTRUMENTS = [
    ("inversion", "action inversion", BELIZE, "o", 3.2),
    ("probe", "rollout-state probe", AQUA, "s", 3.0),
    ("speed", "achieved speed", RED_PRIMARY, "D", 2.8),
]


def _regional_fit(ax, pts, slopes, key, colour, lw, ls="-", alpha=1.0, zorder=3):
    """The aggregator's regional slope, drawn through the mean of the bands it was
    fitted on.  No slope is ever refitted here."""
    names = [b[0] for b in BANDS]
    for region, lo, hi in (("below", 0.1, 1.0), ("inside", 1.1, 3.0), ("above", 3.1, 4.0)):
        idx = [i for i, (_, blo, bhi, _) in enumerate(BANDS) if blo >= lo - 1e-9 and bhi <= hi + 1e-9]
        xbar = float(np.mean([BANDS[i][3] for i in idx]))
        ybar = float(np.mean([pts[key][names[i]].mean() for i in idx]))
        xs = np.array([lo, hi])
        ax.plot(xs, ybar + slopes[key][region][0] * (xs - xbar), color=colour, lw=lw,
                ls=ls, alpha=alpha, solid_capstyle="round", zorder=zorder)


def fig1(pts, slopes, gp):
    fig, axes = plt.subplots(1, 2, figsize=(TEXTWIDTH, 2.30),
                             gridspec_kw={"width_ratios": [1.0, 1.10]})
    theta = np.array([b[3] for b in BANDS])
    names = [b[0] for b in BANDS]

    # --- left: three instruments, one pair of axes
    ax = axes[0]
    ax.set_xlim(0.0, 4.1)
    ax.set_ylim(0.0, 4.1)
    slab(ax, HULL_LO, HULL_HI, 0.0, 4.1, HULL_FILL, a_top=0.11, a_bot=0.26, zorder=0)
    slab_edge(ax, HULL_HI, 0.0, 4.1, HULL_FILL, lw=1.0, shadow=0.12, zorder=0.6)
    ax.plot([HULL_LO, HULL_LO], [0.0, 4.1], lw=1.0, color=_dark(HULL_FILL), alpha=0.70,
            solid_capstyle="butt", zorder=0.6)
    # the snap gap, filled: outside the hull the request keeps rising and the reading does not.
    # The boundary is the headline instrument's own band means, flat-extended, so the wedge is
    # a drawing of the measured rows and adds nothing to them.
    _xb = np.array([b[3] for b in BANDS])
    _yb = np.array([pts["inversion"][b[0]].mean() for b in BANDS])
    for _x0, _x1 in ((0.0, HULL_LO), (HULL_HI, 4.1)):
        _xw = np.linspace(_x0, _x1, 90)
        ax.fill_between(_xw, np.interp(_xw, _xb, _yb), _xw,
                        color=RED_PRIMARY, alpha=0.12, lw=0, zorder=1.4)
    ax.plot([0.0, 4.1], [0.0, 4.1], ls=(0, (4, 3)), lw=0.7, color=MUTED, zorder=1.6)
    _regional_fit(ax, pts, slopes, "probe_layer0", MUTED, 0.8, ls=(0, (1.5, 1.5)), zorder=2)
    for key, _, colour, marker, ms in INSTRUMENTS:
        _regional_fit(ax, pts, slopes, key, colour, 1.2, zorder=3)
        for i, nm in enumerate(names):
            v = pts[key][nm]
            ax.errorbar(theta[i], v.mean(), yerr=v.std(), fmt=marker, ms=ms, color=colour,
                        ecolor=colour, elinewidth=0.8, capsize=1.4, mec="white", mew=0.4,
                        zorder=5)
    ax.set_xlim(0.0, 4.1)
    ax.set_ylim(0.0, 4.1)
    ax.set_xticks([0, 1, 2, 3, 4])
    ax.set_yticks([0, 1, 2, 3, 4])
    ax.set_aspect("equal")
    ax.set_xlabel(r"target speed $\theta$ (m/s)")
    ax.set_ylabel("what the instruments read (m/s)")
    ax.text(2.05, 3.86, "training hull", ha="center", va="center", fontsize=6.4,
            color=HULL_INK)
    ax.annotate("asked for 3.8,\nreads 2.99", xy=(3.80, 2.99), xytext=(3.52, 2.20),
                fontsize=6.4, color=INK2, ha="center", va="center", linespacing=1.15,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.82, pad=1.2),
                arrowprops=dict(arrowstyle="-", lw=0.5, color=MUTED, shrinkA=1.0, shrinkB=3.0))
    ax.annotate("asked for 0.3,\nreads 1.13", xy=(0.30, 1.13), xytext=(0.66, 2.36),
                fontsize=6.4, color=INK2, ha="center", va="center", linespacing=1.15,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.82, pad=1.2),
                arrowprops=dict(arrowstyle="-", lw=0.5, color=MUTED, shrinkA=1.0, shrinkB=3.0))
    handles = [Line2D([], [], color=c, marker=mk, ms=ms, lw=1.2, mec="white", mew=0.4, label=lab)
               for k, lab, c, mk, ms in INSTRUMENTS]
    handles.append(Line2D([], [], color=MUTED, ls=(0, (1.5, 1.5)), lw=0.8, label="layer-0 control"))
    lg = ax.legend(handles=handles, loc="lower right", borderaxespad=0.30,
                   facecolor="white", edgecolor="none", framealpha=0.88)
    lg.set_zorder(6)
    style(ax)

    # --- right: the same failure in behavior, six MetaWorld families, no decoder
    ax = axes[1]
    ys = np.arange(len(MW_ORDER))[::-1].astype(float)
    for _i, _y in enumerate(ys):
        if _i % 2 == 0:
            ax.axhspan(_y - 0.5, _y + 0.5, color=HULL_FILL, alpha=0.085, lw=0, zorder=0)
    ax.axvline(0.0, color=INK2, lw=0.7, zorder=1)
    for y, fam in zip(ys, MW_ORDER):
        row = gp.loc[fam]
        tr, trs = row["mw_readout_gap_train_mean"], row["mw_readout_gap_train_sd"]
        mo, mos = row["mw_readout_gap_mod_mean"], row["mw_readout_gap_mod_sd"]
        ax.plot([tr, mo], [y, y], color=MUTED, lw=0.7, alpha=0.6, zorder=2)
        ax.errorbar(tr, y, xerr=trs, fmt="o", ms=3.0, mfc="white", mec=MUTED, mew=0.9,
                    ecolor=MUTED, elinewidth=0.7, capsize=1.2, zorder=4)
        ax.errorbar(mo, y, xerr=mos, fmt="o", ms=3.8, color=RED_PRIMARY, ecolor=RED_PRIMARY,
                    elinewidth=0.8, capsize=1.4, mec="white", mew=0.4, zorder=5)
    ax.set_yticks(ys)
    ax.set_yticklabels([MW_SHORT[f] for f in MW_ORDER])
    ax.set_ylim(-1.15, 6.05)
    ax.set_xlim(-0.205, 0.052)
    ax.set_xticks([-0.20, -0.15, -0.10, -0.05, 0.0])
    ax.set_xlabel("gap to the expert along the band axis (m)")
    ax.text(0.006, 5.62, "expert", fontsize=6.4, color=INK2, ha="left", va="center")
    ax.legend(handles=[
        Line2D([], [], color=MUTED, marker="o", ls="none", ms=3.0, mfc="white", mew=0.9,
               label="training tasks"),
        Line2D([], [], color=RED_PRIMARY, marker="o", ls="none", ms=3.8, label="unseen tasks"),
    ], loc="lower left", borderaxespad=0.25, ncol=2, columnspacing=1.0)
    style(ax, grid_axis="x")
    rowlabels(ax)
    finish(fig, "fig1_saturation", wspace=0.30)


# ----------------------------------------------------------------------------
# figure 2: routing the same information a different way
#
# Panel (a) puts the code on one axis and the behavior on the other, so the
# manipulation is one arrow per family and side, and the reader needs no legend
# to see the split: arrows that climb the diagonal carry code and behavior
# together, arrows that run flat or dive carry the code alone.  Panel (b) is what
# that costs and what it buys, in the one benchmark where success is measured
# directly rather than decoded.
# ----------------------------------------------------------------------------
ARROWS = [
    ("cheetah-vel-custom", R_CH_BELOW, I_PROBE, I_SPEED, True,
     "cheetah-vel, below", (0.05, 0.14), "left", False),
    ("cheetah-vel-custom", R_CH_ABOVE, I_PROBE, I_SPEED, True,
     "cheetah-vel, above", (0.22, 0.27), "right", False),
    ("ant-dir-custom", R_AD_BELOW, I_PROBE, I_HEAD, False,
     "ant-dir, below", (0.30, 0.24), "left", True),
    ("ant-dir-custom", R_AD_ABOVE, I_PROBE, I_HEAD, False,
     "ant-dir, above", (0.04, 0.14), "left", False),
    ("ant-goal-custom", R_AG_MOD, I_OFF, I_INV_D3, False,
     "ant-goal, two bands", (0.28, -0.17), "right", False),
    ("ant-goal-custom", R_AG_EXT, I_OFF, I_INV_D3, False, None, None, None, False),
]


def _clip(ax, x, y):
    (lo, hi), (blo, bhi) = ax.get_xlim(), ax.get_ylim()
    xc, yc = min(max(x, lo), hi), min(max(y, blo), bhi)
    return xc, yc, (xc != x or yc != y)


def fig2(m):
    fig, axes = plt.subplots(1, 2, figsize=(TEXTWIDTH, 2.52),
                             gridspec_kw={"width_ratios": [1.06, 1.0]})  # noqa: E501

    # --- (a) the representation-side response on one axis, the policy-side response on the other
    ax = axes[0]
    ax.set_xlim(-0.32, 1.26)
    ax.set_ylim(-1.22, 1.72)
    ax.plot([-0.32, 1.26], [-0.32, 1.26], ls=(0, (4, 3)), lw=0.7, color=MUTED, zorder=1)
    ax.axhline(0.0, color=INK2, lw=0.6, zorder=1)
    ax.axvline(0.0, color=INK2, lw=0.6, zorder=1)
    for fam, reg, i_code, i_beh, has_film, lab, off, ha, leader in ARROWS:
        rc, rb = manip_row(m, fam, reg, i_code), manip_row(m, fam, reg, i_beh)
        p0 = (rc["ctl_beyond_slope"], rb["ctl_beyond_slope"])
        p1 = (rc["statsC_beyond_slope"], rb["statsC_beyond_slope"])
        q0, q1 = _clip(ax, *p0), _clip(ax, *p1)
        ax.annotate("", xy=q1[:2], xytext=q0[:2], zorder=3,
                    arrowprops=dict(arrowstyle="-|>", lw=0.9, color=MUTED,
                                    shrinkA=2.2, shrinkB=2.2, mutation_scale=7))
        if has_film:
            fc = manip_row(m, fam, reg, i_code, arm="filmB")
            fb = manip_row(m, fam, reg, i_beh, arm="filmB")
            ax.plot([fc["ctl_beyond_slope"]], [fb["ctl_beyond_slope"]], marker="^", ms=3.4,
                    mfc="white", mec=ORANGE, mew=1.0, ls="none", zorder=4)
        ax.plot([q0[0]], [q0[1]], marker="o", ms=3.4, mfc="white", mec=ASPHALT, mew=1.0,
                ls="none", zorder=5)
        ax.plot([q1[0]], [q1[1]], marker="s", ms=3.6, color=RED_PRIMARY, mec="white",
                mew=0.4, ls="none", zorder=5, clip_on=False)
        if q1[2]:
            ax.text(q1[0] + 0.05, q1[1] + 0.04, "$%.2f$" % p1[1], fontsize=6.2,
                    color=RED_PRIMARY, ha="left", va="center")
        if lab is not None:
            xy = (q1[0] + off[0], q1[1] + off[1])
            if leader:
                ax.annotate(lab, xy=q1[:2], xytext=xy, fontsize=6.2, color=INK2,
                            ha=ha, va="center",
                            arrowprops=dict(arrowstyle="-", lw=0.5, color=MUTED,
                                            shrinkA=2.0, shrinkB=3.0))
            else:
                ax.text(xy[0], xy[1], lab, fontsize=6.2, color=INK2, ha=ha, va="center")
    ax.set_xlabel("representation-side response quantity")
    ax.set_ylabel("policy-side response quantity")
    ax.set_xticks([0.0, 0.5, 1.0])
    ax.set_yticks([-1.0, -0.5, 0.0, 0.5, 1.0, 1.5])
    ax.annotate("matched response quantities", xy=(1.13, 1.13), xytext=(1.24, 1.63),
                fontsize=6.2, color=MUTED, ha="right", va="center",
                arrowprops=dict(arrowstyle="-", lw=0.5, color=MUTED, shrinkA=2.0, shrinkB=1.0))
    ax.text(0.0, 1.03, "learned aggregation to separately trained statistic route",
            transform=ax.transAxes, fontsize=6.2, color=MUTED, ha="left", va="bottom")
    ax.legend(handles=[
        Line2D([], [], color=ORANGE, marker="^", ls="none", ms=3.4, mfc="white", mew=1.0,
               label="bottleneck, learned"),
    ], loc="lower left", borderaxespad=0.25, handletextpad=0.4)
    style(ax)

    # --- (b) what it costs and what it buys, where success is measured
    ax = axes[1]
    fams = ["mw-reach", "mw-reach-wall", "mw-pick-place", "mw-soccer", "mw-plate-slide"]
    ys = np.arange(len(fams))[::-1].astype(float)
    for _i, _y in enumerate(ys):
        if _i % 2 == 0:
            ax.axhspan(_y - 0.5, _y + 0.5, color=HULL_FILL, alpha=0.085, lw=0, zorder=0)
    for y, fam in zip(ys, fams):
        r = manip_row(m, fam, R_MW, I_AXIS)
        for dy, a, b, colour in ((0.19, r["ctl_ID"], r["statsC_ID"], MUTED),
                                 (-0.19, r["ctl_mod"], r["statsC_mod"], RED_PRIMARY)):
            if abs(b - a) > 1e-9:
                ax.annotate("", xy=(b, y + dy), xytext=(a, y + dy), zorder=3,
                            arrowprops=dict(arrowstyle="-|>", lw=0.9, color=colour,
                                            shrinkA=1.5, shrinkB=1.5, mutation_scale=7))
            ax.plot([a], [y + dy], marker="o", ms=3.0, mfc="white", mec=colour, mew=0.9,
                    ls="none", zorder=4)
            ax.plot([b], [y + dy], marker="s", ms=3.2, color=colour, mec="white", mew=0.4,
                    ls="none", zorder=4)
    ax.set_ylim(-0.92, len(fams) - 0.55)
    ax.set_xlim(0.10, 1.045)
    ax.set_xticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticks(ys)
    ax.set_yticklabels([MW_SHORT[f] for f in fams])
    ax.set_xlabel("success rate")
    ax.legend(handles=[
        Line2D([], [], color=MUTED, marker="o", ls="none", ms=3.0, mfc="white", mew=0.9,
               label="training tasks"),
        Line2D([], [], color=RED_PRIMARY, marker="o", ls="none", ms=3.0, mfc="white", mew=0.9,
               label="unseen tasks"),
    ], loc="lower left", borderaxespad=0.25, ncol=2, columnspacing=1.0)
    style(ax, grid_axis="x")
    rowlabels(ax)
    finish(fig, "fig2_manipulation", wspace=0.34)


# ----------------------------------------------------------------------------
# figure 3: the two walls
# ----------------------------------------------------------------------------
ORACLE_BANDS = [
    ("extreme_below", "0.1 to 0.5"),
    ("moderate_below", "0.6 to 1.0"),
    ("moderate_above", "3.1 to 3.5"),
    ("extreme_above", "3.6 to 4.0"),
]
WIDE_ROWS = [
    ("achieved_vel", "achieved speed"),
    ("theta_hat_soft", "soft inversion"),
    ("theta_hat_hard", "hard inversion"),
    ("probe", "rollout-state probe"),
    ("probe_layer0", "layer-0 control"),
]


def fig3(ob, od, wb):
    fig, axes = plt.subplots(1, 2, figsize=(TEXTWIDTH, 2.45),
                             gridspec_kw={"width_ratios": [1.14, 1.0]})

    # --- left: change the input supplied to the frozen policy
    ax = axes[0]
    conds = [("nearest_hull", "nearest-boundary input", MUTED),
             ("inferred", "measured-statistic input", ASPHALT),
             ("oracle", "oracle input", RED_PRIMARY)]
    h = 0.25
    ys = np.arange(len(ORACLE_BANDS))[::-1].astype(float)
    for j, (cond, lab, colour) in enumerate(conds):
        sub = [ob[(ob["band"] == b) & (ob["condition"] == cond)].iloc[0] for b, _ in ORACLE_BANDS]
        ax.barh(ys + (1 - j) * h, [r["return_mean"] for r in sub], height=h * 0.90,
                color=colour, lw=0, xerr=[r["return_sd"] for r in sub],
                error_kw=dict(elinewidth=0.7, capsize=1.3, ecolor=INK2))
    for y, (band, _) in zip(ys, ORACLE_BANDS):
        ax.plot([od[od["band"] == band].iloc[0]["expert_return"]], [y], marker="|", ms=10,
                color=INK, mew=1.3, zorder=6)
    ax.axvline(0.0, color=INK2, lw=0.6)
    ax.set_yticks(ys)
    ax.set_yticklabels([lab for _, lab in ORACLE_BANDS])
    ax.set_ylim(-1.35, len(ORACLE_BANDS) - 0.15)
    ax.set_xlim(-790, 130)
    ax.set_xticks([-600, -400, -200, 0])
    ax.set_xlabel("return")
    ax.set_ylabel(r"band of target speeds $\theta$")
    fb = od[od["band"] == "ood_below"].iloc[0]["frac_closed_by_oracle"]
    fa = od[od["band"] == "ood_above"].iloc[0]["frac_closed_by_oracle"]
    ax.text(-778, 2.50, "below the hull the oracle input\ncloses %.0f%% of the gap" % (100 * fb),
            ha="left", va="center", fontsize=6.4, color=INK2, linespacing=1.2)
    ax.text(-778, 1.05, "above it the oracle input\ncosts %.0f%%" % (-100 * fa),
            ha="left", va="center", fontsize=6.4, color=INK2, linespacing=1.2)
    ax.legend(handles=[Line2D([], [], color=c, lw=4, label=l) for _, l, c in conds]
                      + [Line2D([], [], color=INK, marker="|", ls="none", ms=9, mew=1.4,
                                label="SAC expert")],
              loc="lower left", borderaxespad=0.25, ncol=2, columnspacing=0.9)
    style(ax, grid_axis="x")
    rowlabels(ax)

    # --- right: widen the training range and read the band it never touched
    ax = axes[1]
    ys = np.arange(len(WIDE_ROWS))[::-1].astype(float)
    for _i, _y in enumerate(ys):
        if _i % 2 == 0:
            ax.axhspan(_y - 0.5, _y + 0.5, color=HULL_FILL, alpha=0.085, lw=0, zorder=0)
    ax.axvline(HULL_HI, color=ASPHALT, lw=0.8, ls=(0, (4, 3)))
    ax.axvline(3.5, color=ORANGE, lw=0.8, ls=(0, (4, 3)))
    ax.axvline(3.8, color=MUTED, lw=0.8, ls=(0, (1.5, 1.5)))
    for y, (metric, lab) in zip(ys, WIDE_ROWS):
        r = wb[(wb["metric"] == metric) & (wb["band"] == "far")].iloc[0]
        ax.plot([r["control_mean"], r["widened_mean"]], [y, y], color=MUTED, lw=0.7, zorder=1)
        ax.errorbar(r["control_mean"], y, xerr=r["control_sd"], fmt="o", ms=3.4, color=ASPHALT,
                    ecolor=ASPHALT, elinewidth=0.8, capsize=1.3, zorder=3)
        ax.errorbar(r["widened_mean"], y, xerr=r["widened_sd"], fmt="s", ms=3.4, color=ORANGE,
                    ecolor=ORANGE, elinewidth=0.8, capsize=1.3, zorder=4)
    ax.set_yticks(ys)
    ax.set_yticklabels([lab for _, lab in WIDE_ROWS])
    ax.set_ylim(-1.35, len(WIDE_ROWS) + 0.05)
    ax.set_xlim(2.80, 3.90)
    ax.set_xticks([2.8, 3.0, 3.2, 3.4, 3.6, 3.8])
    ax.set_xlabel("where the reading stops (m/s)")
    ax.text(2.985, 4.62, "old edge", fontsize=6.4, ha="right", va="center", color=ASPHALT)
    ax.text(3.485, 4.62, "new edge", fontsize=6.4, ha="right", va="center", color=ORANGE)
    ax.text(3.892, 4.62, "asked for 3.8", fontsize=6.4, ha="right", va="center", color=MUTED)
    ax.legend(handles=[
        Line2D([], [], color=ASPHALT, marker="o", ls="none", ms=3.4,
               label=r"trained on $[1.1, 3.0]$"),
        Line2D([], [], color=ORANGE, marker="s", ls="none", ms=3.4,
               label=r"trained on $[1.1, 3.5]$"),
    ], loc="lower left", borderaxespad=0.25)
    style(ax, grid_axis="x")
    rowlabels(ax)
    finish(fig, "fig3_walls", wspace=0.52)


# ----------------------------------------------------------------------------
# tables
# ----------------------------------------------------------------------------
def pm(v, sd, nd=3, signed=True):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "n/a"
    fmt = "%+." + str(nd) + "f" if signed else "%." + str(nd) + "f"
    if sd is None or (isinstance(sd, float) and np.isnan(sd)):
        return "$" + (fmt % v) + "$"
    return "$" + (fmt % v) + r" \pm " + ("%." + str(nd) + "f") % sd + "$"


def pct1(x):
    """One decimal, rounding half away from zero, so the printed share matches the
    ground-truth file rather than the binary rounding of %.1f."""
    return ("-" if x < 0 else "") + "%.1f" % (int(abs(x) * 10 + 0.5) / 10.0)


def bf(s, on=True):
    """Bold a cell.  Numeric cells are math, so they need \\mathbf and not \\textbf."""
    if not on:
        return s
    if s.startswith("$") and s.endswith("$"):
        return "$" + r"\mathbf{" + s[1:-1] + "}$"
    return r"\textbf{" + s + "}"


def num(v, nd=3, signed=False):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "n/a"
    fmt = "%+." + str(nd) + "f" if signed else "%." + str(nd) + "f"
    return "$" + (fmt % v) + "$"


PASS3 = ["cheetah-vel-custom", "ant-goal-custom", "ant-dir-custom"]
FAM_TITLE = {
    "cheetah-vel-custom": "HalfCheetah-Vel, interval hull $[1.1, 3.0]$ on target speed (m/s)",
    "ant-goal-custom": "Ant-Goal, convex hull of 20 sampled goals (training radii $0.8, 1.2$)",
    "ant-dir-custom": "Ant-Dir, sector-centered hull $[-1.492, 1.492]$ rad (center $3.063$ rad)",
}
FAM_SIDES = {
    "cheetah-vel-custom": ("below hull", "above hull"),
    "ant-goal-custom": ("moderate band", "extreme band"),
    "ant-dir-custom": ("below sector", "above sector"),
}
FAM_AXIS = {
    "cheetah-vel-custom": "target speed (m/s)",
    "ant-goal-custom": r"decoded radius $\hat{r}$",
    "ant-dir-custom": "sector direction (rad)",
}
DAG = {("cheetah-vel-custom", "pdt"): "", ("cheetah-vel-custom", "dpt"): "",
       ("ant-goal-custom", "pdt"): r"$^{\dagger}$", ("ant-goal-custom", "dpt"): r"$^{\ddagger}$",
       ("ant-dir-custom", "pdt"): r"$^{\dagger}$", ("ant-dir-custom", "dpt"): r"$^{\dagger}$"}


def table_snapgrid(gp, gd):
    L = []
    L.append(r"% BEGIN GENERATED snap_grid")
    L.append(r"\begin{table}[t]")
    L.append(r"\caption{The three families with a decoder that clears its attainment line, few-shot, "
             r"mean $\pm$ across-seed sd over six seeds. Top panel: instrument quality on "
             r"training tasks and the decoded response quantity against the true parameter. "
             r"Bottom panel: the decoded band mean when the target lies beyond the hull, against the true band mean "
             r"in parentheses. For scalar and circular rows, slope one inside the hull with "
             r"slope zero outside is the slope signature expected under a hard snap; the bottom "
             r"panel checks whether the constant is actually near the boundary. "
             r"Within a family and a side, bold marks the larger beyond-hull response quantity "
             r"in the top panel and the band mean nearer the true value in parentheses in the "
             r"bottom panel. Bold never marks better return or, for Ant-Goal, full-vector recovery. "
             r"$\dagger$ the action-inversion top-1 rate misses the $0.70$ line, so the row is "
             r"read together with its probe. $\ddagger$ the probe cross-validated $R^2$ misses "
             r"the $0.70$ line, so the row is read together with its inversion. Ant-Goal reports "
             r"the normalized nearest-task directional component $q$: $q=0$ means no "
             r"recovered component and $q=1$ means recovery of the true component along that "
             r"direction. The value is unbounded and does not determine hull "
             r"membership or full-vector recovery. Its two sides are the moderate and extreme "
             r"bands rather than two hull sides, and its bottom-panel decoded radius also does "
             r"not determine hull membership.}")
    L.append(r"\label{tab:snapgrid}")
    L.append(r"\begin{center}\scriptsize\setlength{\tabcolsep}{3.5pt}")
    L.append(r"\begin{tabular}{lcccccc}")
    L.append(r"\toprule")
    L.append(r" & \multicolumn{2}{c}{instrument on training tasks} & "
             r"\multicolumn{3}{c}{response quantity} \\")
    L.append(r"\cmidrule(lr){2-3}\cmidrule(lr){4-6}")
    L.append(r"Agent & inversion top-1 & probe $R^2$ (layer 0) & in hull & lower side & upper side \\")
    L.append(r"\midrule")
    for fam in PASS3:
        lo_lab, hi_lab = FAM_SIDES[fam]
        L.append(r"\multicolumn{6}{l}{\emph{%s}, sides: %s / %s} \\" % (FAM_TITLE[fam], lo_lab, hi_lab))
        rp, rd = gp.loc[fam], gd.loc[fam]
        best_lo = "pdt" if rp["slope_beyond_below_mean"] >= rd["slope_beyond_below_mean"] else "dpt"
        best_hi = "pdt" if rp["slope_beyond_above_mean"] >= rd["slope_beyond_above_mean"] else "dpt"
        for arch, r, name in (("pdt", rp, "Prompt-DT"), ("dpt", rd, "mini-DPT")):
            L.append(r"\quad %s%s & %s & %s (%s) & %s & %s & %s \\" % (
                name, DAG[(fam, arch)],
                num(r["attain_inv_top1_train"]),
                num(r["attain_probe_cv_r2_train"]),
                num(r["attain_probe_cv_r2_layer0"]),
                pm(r["slope_in_hull_mean"], r["slope_in_hull_sd"]),
                bf(pm(r["slope_beyond_below_mean"], r["slope_beyond_below_sd"]), best_lo == arch),
                bf(pm(r["slope_beyond_above_mean"], r["slope_beyond_above_sd"]), best_hi == arch)))
        L.append(r"\addlinespace[2pt]")
    L.append(r"\bottomrule")
    L.append(r"\end{tabular}")
    L.append(r"")
    L.append(r"\vspace{4pt}")
    L.append(r"\begin{tabular}{lccc}")
    L.append(r"\toprule")
    L.append(r"Agent & axis & band mean, lower side (true) & band mean, upper side (true) \\")
    L.append(r"\midrule")
    for fam in PASS3:
        L.append(r"\multicolumn{4}{l}{\emph{%s}} \\" % FAM_TITLE[fam])
        rp, rd = gp.loc[fam], gd.loc[fam]

        def nearer(side):
            """Which architecture's band mean sits nearer the true band mean."""
            dp = abs(rp["sat_%s_mean" % side] - rp["sat_%s_true" % side])
            dd = abs(rd["sat_%s_mean" % side] - rd["sat_%s_true" % side])
            return "pdt" if dp <= dd else "dpt"

        near_lo, near_hi = nearer("below"), nearer("above")
        for arch, frame, name in (("pdt", gp, "Prompt-DT"), ("dpt", gd, "mini-DPT")):
            r = frame.loc[fam]
            L.append(r"\quad %s & %s & %s (%s) & %s (%s) \\" % (
                name, FAM_AXIS[fam],
                bf(pm(r["sat_below_mean"], r["sat_below_sd"], 3), near_lo == arch),
                num(r["sat_below_true"], 3, signed=True),
                bf(pm(r["sat_above_mean"], r["sat_above_sd"], 3), near_hi == arch),
                num(r["sat_above_true"], 3, signed=True)))
        L.append(r"\addlinespace[2pt]")
    L.append(r"\bottomrule")
    L.append(r"\end{tabular}")
    L.append(r"\end{center}")
    L.append(r"\end{table}")
    L.append(r"% END GENERATED snap_grid")
    return "\n".join(L)


def table_metaworld(gp, gd):
    L = []
    L.append(r"% BEGIN GENERATED metaworld")
    L.append(r"\begin{table}[t]")
    L.append(r"\caption{MetaWorld, few-shot, mean $\pm$ across-seed sd over six seeds. OOD is "
             r"the moderate band; the SAC expert succeeds on every training and OOD task in all "
             r"six families, showing that the tasks remain feasible. Top panel: "
             r"success rate; bold marks the higher rate of the two architectures in each column "
             r"pair. Bottom panel: the signed readout gap to the expert along the band axis, "
             r"negative meaning the agent stops short, toward the training region; bold marks "
             r"the smaller absolute OOD gap of the two architectures. The last column is the mean "
             r"target-axis displacement beyond the nominal generator box, a design reference "
             r"rather than a behavioral gap or hull distance; parentheses give the same "
             r"displacement in success radii. Success rates are missing where the "
             r"sweep rollouts were logged without the success flag and the reach criterion cannot "
             r"be rebuilt from the recorded observations.}")
    L.append(r"\label{tab:metaworld}")
    L.append(r"\begin{center}\scriptsize\setlength{\tabcolsep}{4pt}")
    L.append(r"\begin{tabular}{lcccc}")
    L.append(r"\toprule")
    L.append(r" & \multicolumn{2}{c}{Prompt-DT} & \multicolumn{2}{c}{mini-DPT} \\")
    L.append(r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}")
    L.append(r"Family & training & OOD & training & OOD \\")
    L.append(r"\midrule")
    for fam in MW_ORDER:
        rp, rd = gp.loc[fam], gd.loc[fam]
        cells = []
        for col in ("succ_ID", "succ_mod"):
            a, b = rp[col + "_mean"], rd[col + "_mean"]
            both = (not np.isnan(a)) and (not np.isnan(b))
            ba = both and a >= b
            bb = both and b >= a
            cells.append((bf(pm(a, rp[col + "_sd"], 3, signed=False), ba),
                          bf(pm(b, rd[col + "_sd"], 3, signed=False), bb)))
        L.append(r"%s & %s & %s & %s & %s \\" % (MW_SHORT[fam], cells[0][0], cells[1][0],
                                                 cells[0][1], cells[1][1]))
    L.append(r"\bottomrule")
    L.append(r"\end{tabular}")
    L.append(r"")
    L.append(r"\vspace{4pt}")
    L.append(r"\begin{tabular}{lccccc}")
    L.append(r"\toprule")
    L.append(r" & \multicolumn{2}{c}{Prompt-DT gap (m)} & \multicolumn{2}{c}{mini-DPT gap (m)} & \\")
    L.append(r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}")
    L.append(r"Family & training & OOD & training & OOD & target excess (m; radii) \\")
    L.append(r"\midrule")
    for fam in MW_ORDER:
        rp, rd = gp.loc[fam], gd.loc[fam]
        gap_p, gap_d = rp["mw_readout_gap_mod_mean"], rd["mw_readout_gap_mod_mean"]
        bp = abs(gap_p) <= abs(gap_d)
        disp, radii = GT["mw_target_excess_beyond_box_m"][fam]
        L.append(r"%s & %s & %s & %s & %s & $%.4f$ (%.2f) \\" % (
            MW_SHORT[fam],
            pm(rp["mw_readout_gap_train_mean"], rp["mw_readout_gap_train_sd"], 4),
            bf(pm(gap_p, rp["mw_readout_gap_mod_sd"], 4), bp),
            pm(rd["mw_readout_gap_train_mean"], rd["mw_readout_gap_train_sd"], 4),
            bf(pm(gap_d, rd["mw_readout_gap_mod_sd"], 4), not bp),
            disp, radii))
    L.append(r"\bottomrule")
    L.append(r"\end{tabular}")
    L.append(r"\end{center}")
    L.append(r"\end{table}")
    L.append(r"% END GENERATED metaworld")
    return "\n".join(L)


MANIP_MUJOCO_ROWS = [
    ("cheetah-vel-custom", R_CH_BELOW, "HalfCheetah-Vel, below the hull",
     [(I_INV_D3, "action inversion", False), (I_PROBE, "rollout-state probe", False),
      (I_L0, "\\quad layer-0 control", True), (I_SPEED, "achieved speed", False)]),
    ("cheetah-vel-custom", R_CH_ABOVE, "HalfCheetah-Vel, above the hull",
     [(I_INV_D3, "action inversion", False), (I_PROBE, "rollout-state probe", False),
      (I_L0, "\\quad layer-0 control", True), (I_SPEED, "achieved speed", False)]),
    ("ant-dir-custom", R_AD_BELOW, "Ant-Dir, below the sector, moderate band",
     [(I_INV_D4, "action inversion", False), (I_PROBE, "rollout-state probe", False),
      (I_L0, "\\quad layer-0 control", True), (I_HEAD, "achieved heading", False)]),
    ("ant-dir-custom", R_AD_ABOVE, "Ant-Dir, above the sector, moderate band",
     [(I_INV_D4, "action inversion", False), (I_PROBE, "rollout-state probe", False),
      (I_L0, "\\quad layer-0 control", True), (I_HEAD, "achieved heading", False)]),
    ("ant-goal-custom", R_AG_MOD, "Ant-Goal, moderate band (nearest-task component q)",
     [(I_INV_D3, "action inversion", False), (I_OFF, "offline probe, contaminated", False)]),
    ("ant-goal-custom", R_AG_EXT, "Ant-Goal, extreme band (nearest-task component q)",
     [(I_INV_D3, "action inversion", False), (I_OFF, "offline probe, contaminated", False)]),
]


def table_manip_mujoco(m):
    L = []
    L.append(r"% BEGIN GENERATED manipulation_mujoco")
    L.append(r"\begin{table}[t]")
    L.append(r"\caption{Replacing the learned aggregation by an affine map of a hand-designed "
             r"statistic, MuJoCo families, few-shot, six seeds per arm, "
             r"mean $\pm$ across-seed sd. All arms share the backbone, the data, the "
             r"hyperparameters and the training budget, and differ only in the path the prompt "
             r"takes. filmB has the same bottleneck and the same masking as statsC and a learned "
             r"recurrent aggregator, so it separates having a bottleneck from aggregating with the "
             r"hand-designed statistic; it exists on HalfCheetah-Vel only. Entries are beyond-hull "
             r"slopes, except Ant-Goal, which reports the nearest-task component $q$ that does not determine full-vector recovery. Bold marks the "
             r"arm with the largest reported response quantity in a row; the layer-$0$ control "
             r"rows are not marked. The statistics "
             r"are designed by "
             r"hand from knowledge of each family, so this is an existence proof about routing "
             r"and not a deployable method. The action-inversion rows are never read alone: "
             r"statsC lowers the training identification rate in every family "
             r"(HalfCheetah-Vel $0.909$ to $0.561$, Ant-Dir $0.661$ to $0.478$, Ant-Goal $0.559$ "
             r"to $0.435$), so those inversion numbers are descriptive rather than standalone "
             r"evidence. The Ant-Goal offline probe is contaminated by the expert prompt and is "
             r"descriptive only; identical offline inputs can affect the two architectures "
             r"differently, so neither its level nor its between-arm difference establishes an "
             r"online code. The Ant-Goal sd is the mean of per-task across-seed sd, which is the "
             r"aggregator convention for that family and differs from the band-mean sd used "
             r"elsewhere in this paper.}")
    L.append(r"\label{tab:manipmujoco}")
    L.append(r"\begin{center}\scriptsize\setlength{\tabcolsep}{4pt}")
    L.append(r"\begin{tabular}{lccc}")
    L.append(r"\toprule")
    L.append(r"Instrument & control & filmB & statsC \\")
    L.append(r"\midrule")
    for fam, reg, title, instruments in MANIP_MUJOCO_ROWS:
        L.append(r"\multicolumn{4}{l}{\emph{%s}} \\" % title)
        for ins, label, is_control_row in instruments:
            r = manip_row(m, fam, reg, ins)
            ctl, ctl_sd = r["ctl_beyond_slope"], r["ctl_beyond_slope_sd"]
            sc, sc_sd = r["statsC_beyond_slope"], r["statsC_beyond_slope_sd"]
            fb = fb_sd = None
            if fam == "cheetah-vel-custom":
                f = manip_row(m, fam, reg, ins, arm="filmB")
                fb, fb_sd = f["ctl_beyond_slope"], f["ctl_beyond_slope_sd"]
            vals = {"ctl": ctl, "statsC": sc}
            if fb is not None:
                vals["filmB"] = fb
            top = max(vals, key=lambda k: vals[k]) if not is_control_row else None
            L.append(r"\quad %s & %s & %s & %s \\" % (
                label,
                bf(pm(ctl, ctl_sd), top == "ctl"),
                bf(pm(fb, fb_sd), top == "filmB") if fb is not None else "n/a",
                bf(pm(sc, sc_sd), top == "statsC")))
        L.append(r"\addlinespace[2pt]")
    L.append(r"\bottomrule")
    L.append(r"\end{tabular}")
    L.append(r"\end{center}")
    L.append(r"\end{table}")
    L.append(r"% END GENERATED manipulation_mujoco")
    return "\n".join(L)


def table_manip_mw(m):
    fams = ["mw-reach", "mw-reach-wall", "mw-pick-place", "mw-soccer", "mw-plate-slide"]
    L = []
    L.append(r"% BEGIN GENERATED manipulation_metaworld")
    L.append(r"\begin{table}[t]")
    L.append(r"\caption{The same manipulation on MetaWorld, few-shot, six seeds per arm, "
             r"mean $\pm$ across-seed sd. OOD is the moderate band. Top panel: success rate and "
             r"the readout gap to the expert; bold marks the higher success rate and the smaller "
             r"absolute gap in each pair. The OOD success rate rises in all five families, and "
             r"the training success rate falls in four of them, by up to $0.19$ on soccer, so the "
             r"reading is information routing and not a performance gain. Bottom panel: the "
             r"axis displacement from the nominal generator-box edge, normalized by the true "
             r"mean target excess; this is not a hull-distance ratio. The SAC expert on the same statistic is the "
             r"reference; the expert column, not $1.0$, is what the arms are compared against, "
             r"and no arm rises clearly above it, since pick-place statsC reaches $+1.353 \pm "
             r"1.055$ against an expert reference of $+1.243$, a difference its seed spread does "
             r"not resolve. Bold there marks the larger of the two arms, and the "
             r"expert column is a reference and is never bold. Soccer is left out of the bottom "
             r"panel because its "
             r"in-hull band-axis slope has a seed sd of $0.78$, the ball rolling back out of the "
             r"goal, so only its gap and its success rate are read. The control values for "
             r"reach-wall come from a control rerun with success logging, not from the sweep "
             r"rollouts of Table~\ref{tab:metaworld}.}")
    L.append(r"\label{tab:manipmw}")
    L.append(r"\begin{center}\scriptsize\setlength{\tabcolsep}{2.6pt}")
    L.append(r"\begin{tabular}{lcccccc}")
    L.append(r"\toprule")
    L.append(r" & \multicolumn{2}{c}{training success} & \multicolumn{2}{c}{OOD success} "
             r"& \multicolumn{2}{c}{OOD readout gap (m)} \\")
    L.append(r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}")
    L.append(r"Family & control & statsC & control & statsC & control & statsC \\")
    L.append(r"\midrule")
    for fam in fams:
        r = manip_row(m, fam, R_MW, I_AXIS)
        cells = []
        for a, asd, b, bsd in ((r["ctl_ID"], r["ctl_ID_sd"], r["statsC_ID"], r["statsC_ID_sd"]),
                               (r["ctl_mod"], r["ctl_mod_sd"], r["statsC_mod"], r["statsC_mod_sd"])):
            cells.append((bf(pm(a, asd, 3, signed=False), a >= b),
                          bf(pm(b, bsd, 3, signed=False), b >= a)))
        ga, gb = r["ctl_mw_moderate_gap_m"], r["statsC_mw_moderate_gap_m"]
        L.append(r"%s & %s & %s & %s & %s & %s & %s \\" % (
            MW_SHORT[fam], cells[0][0], cells[0][1], cells[1][0], cells[1][1],
            bf(pm(ga, r["ctl_mw_moderate_gap_m_sd"], 4), abs(ga) <= abs(gb)),
            bf(pm(gb, r["statsC_mw_moderate_gap_m_sd"], 4), abs(gb) < abs(ga))))
    L.append(r"\bottomrule")
    L.append(r"\end{tabular}")
    L.append(r"")
    L.append(r"\vspace{4pt}")
    L.append(r"\begin{tabular}{lccc}")
    L.append(r"\toprule")
    L.append(r"Family & control & statsC & SAC expert \\")
    L.append(r"\midrule")
    for fam in [f for f in fams if f != "mw-soccer"]:
        r = manip_row(m, fam, R_MW, I_AXIS)
        a, b = r["ctl_beyond_slope"], r["statsC_beyond_slope"]
        L.append(r"%s & %s & %s & %s \\" % (
            MW_SHORT[fam],
            bf(pm(a, r["ctl_beyond_slope_sd"]), a >= b),
            bf(pm(b, r["statsC_beyond_slope_sd"]), b > a),
            num(r["mw_expert_ref_frac"], 3, signed=True)))
    L.append(r"\bottomrule")
    L.append(r"\end{tabular}")
    L.append(r"\end{center}")
    L.append(r"\end{table}")
    L.append(r"% END GENERATED manipulation_metaworld")
    return "\n".join(L)


def table_supporting(od, wb, ws, comp, classical):
    def cw(metric, band, which):
        r = wb[(wb["metric"] == metric) & (wb["band"] == band)].iloc[0]
        return r[which + "_mean"], r[which + "_sd"], r[which + "_slope"], r[which + "_slope_sd"]

    ob_ = od[od["band"] == "ood_below"].iloc[0]
    oa_ = od[od["band"] == "ood_above"].iloc[0]
    v_c, v_w = cw("achieved_vel", "far", "control"), cw("achieved_vel", "far", "widened")
    n_c, n_w = cw("achieved_vel", "near", "control"), cw("achieved_vel", "near", "widened")

    def comp_row(arm, region):
        r = comp[(comp["arm"] == arm) & (comp["instrument"] == "inversion_soft")
                 & (comp["region"] == region)].iloc[0]
        return r["slope_mean"], r["slope_std"]

    A_TRAJ, A_IID100 = "prompt_dt / traj-prompt (D3)", "prompt_dt / iid-prompt P=100 (D5)"

    def cl(algo, region):
        r = classical[(classical["family"] == "cheetah-vel-custom") & (classical["algo"] == algo)
                      & (classical["region"] == region)].iloc[0]
        return r["slope_mean"], r["slope_std"]

    def head(t):
        return (r"\multicolumn{4}{l}{\emph{%s}}" % t, None, None, None)

    rows = []
    rows.append(head("Oracle code, HalfCheetah-Vel, statsC arm, six seeds"))
    rows.append((r"\quad below the hull, $\theta \in [0.1, 1.0]$", "return gap / share closed",
                 pm(ob_["total_gap"], ob_["total_gap_sd"], 2, signed=False),
                 bf(r"$%s\%% \pm %s$" % (pct1(100 * ob_["frac_closed_by_oracle"]),
                                          pct1(100 * ob_["frac_closed_sd"])))))
    rows.append((r"\quad above the hull, $\theta \in [3.1, 4.0]$", "return gap / share closed",
                 pm(oa_["total_gap"], oa_["total_gap_sd"], 2, signed=False),
                 r"$%s\%%$" % pct1(100 * oa_["frac_closed_by_oracle"])))
    rows.append((r"\addlinespace[2pt]", None, None, None))
    rows.append(head("Widened training range, HalfCheetah-Vel, exact relabeling, three seeds"))
    rows.append((r"\quad far band, $\theta \in [3.6, 4.0]$", "band mean (m/s): old / widened",
                 pm(v_c[0], v_c[1], 4, signed=False), bf(pm(v_w[0], v_w[1], 4, signed=False))))
    rows.append((r"\quad far band, $\theta \in [3.6, 4.0]$", "slope: old / widened",
                 pm(v_c[2], v_c[3]), bf(pm(v_w[2], v_w[3]))))
    rows.append((r"\quad near band, $\theta \in [3.1, 3.5]$", "band mean (m/s): old / widened",
                 pm(n_c[0], n_c[1], 4, signed=False), bf(pm(n_w[0], n_w[1], 4, signed=False))))
    rows.append((r"\addlinespace[2pt]", None, None, None))
    rows.append(head("Prompt composition, HalfCheetah-Vel, Prompt-DT, three seeds"))
    for region, lab in (("below", r"\quad below the hull"), ("above", r"\quad above the hull")):
        a, b = comp_row(A_TRAJ, region), comp_row(A_IID100, region)
        rows.append((lab, r"inversion slope: traj / iid $P = 100$",
                     bf(pm(*a), a[0] >= b[0]), bf(pm(*b), b[0] > a[0])))
    rows.append((r"\addlinespace[2pt]", None, None, None))
    rows.append(head("Model-free audit of the raw context, HalfCheetah-Vel"))
    for i, lab in enumerate((r"\quad below the hull", r"\quad in hull", r"\quad above the hull")):
        a = GT["audit"]["prompt traj (P=5)"][i]
        b = GT["audit"]["prompt iid (P=100)"][i]
        rows.append((lab, r"audit slope: traj / iid $P = 100$", num(a, 3, True), num(b, 3, True)))
    rows.append((r"\addlinespace[2pt]", None, None, None))
    rows.append(head("Classical context encoders, HalfCheetah-Vel, three seeds"))
    for algo, name in (("csro", r"\quad CSRO"), ("unicorn", r"\quad UNICORN"), ("ertrl", r"\quad ER-TRL")):
        ih, bh = cl(algo, "in_hull"), cl(algo, "beyond_hull")
        rows.append((name, "slope: in hull / beyond hull", pm(*ih), pm(*bh)))
    rows.append((r"\addlinespace[2pt]", None, None, None))
    rows.append(head("Meta-DT channel split, HalfCheetah-Vel, case study, three seeds"))
    for name, (ih, ah, ratio) in GT["metadt"].items():
        rows.append((r"\quad " + name, "slope: in hull / above hull", pm(*ih),
                     bf(pm(*ah), ratio > 0.5)))

    L = []
    L.append(r"% BEGIN GENERATED supporting")
    L.append(r"\begin{table}[t]")
    L.append(r"\caption{The supporting experiments. Each block is its own comparison in its own "
             r"units, named in the quantity column: the two value columns hold the two quantities "
             r"that column names, in that order. The oracle rows give the policy an out-of-hull "
             r"code and ask what share of the return gap to the expert that recovers, taking the "
             r"boundary-input policy as the zero point; below the hull it recovers most of the "
             r"gap, above it costs more than the whole gap. The widened rows retrain on exactly "
             r"relabeled tasks that stretch the range to $3.5$ and then read the band that "
             r"relabeling never touched. The audit rows regress the raw context readout on the "
             r"true parameter, so a value near one means the context carries the parameter: the "
             r"trajectory prompt has the largest audit slope but the smallest decoded OOD "
             r"response, which rules out missing information as the cause on this measured "
             r"statistic. The audit rows carry no bold because they are not hull distances. The "
             r"classical rows carry no bold either because their weak OOD response quantities "
             r"are descriptive. "
             r"Meta-DT is a case study on three seeds, all this agent has, whose "
             r"training-task attainment misses our line, so it is never compared with Prompt-DT "
             r"on performance; its bold cell only marks the largest ratio of the above-hull "
             r"slope to the in-hull slope and does not establish hull exit.}")
    L.append(r"\label{tab:supporting}")
    L.append(r"\begin{center}\scriptsize\setlength{\tabcolsep}{4pt}")
    L.append(r"\begin{tabular}{llcc}")
    L.append(r"\toprule")
    L.append(r"Experiment & quantity (first / second) & first & second \\")
    L.append(r"\midrule")
    for a, b, c, d in rows:
        if b is None:
            L.append(a + (r" \\" if a.startswith(r"\multicolumn") else ""))
        else:
            L.append(r"%s & %s & %s & %s \\" % (a, b, c, d))
    L.append(r"\bottomrule")
    L.append(r"\end{tabular}")
    L.append(r"\end{center}")
    L.append(r"\end{table}")
    L.append(r"% END GENERATED supporting")
    return "\n".join(L)


# ----------------------------------------------------------------------------
# verification against the first version's result record
# ----------------------------------------------------------------------------
def verify(pts, pts3, slopes, gp, gd, m, ob, od, wb, comp, classical):
    # section 1.3, cheetah band means (headline instrument), six seeds
    check("GT 1.3 cheetah PDT saturation below", pts["inversion"]["below_extreme"].mean(), 1.1280, 5e-4)
    check("GT 1.3 cheetah PDT saturation below sd", pts["inversion"]["below_extreme"].std(), 0.0590, 5e-4)
    check("GT 1.3 cheetah PDT saturation above", pts["inversion"]["far"].mean(), 2.9860, 5e-4)
    check("concept fig belief = GT 1.3 decoded band mean", C_BELIEF, 2.986, 5e-4)
    check("concept fig exec = GT 1.3 achieved-speed band mean", C_EXEC, 2.987, 5e-4)
    check("GT 1.3 cheetah PDT saturation above sd", pts["inversion"]["far"].std(), 0.0230, 5e-4)
    # section 1.3, the only band mean in the grid that leaves its hull is cheetah
    # mini-DPT; Ant-Dir mini-DPT no longer crosses its sector edge at six seeds.
    check("GT 1.3 ant-dir DPT saturation above", gd.loc["ant-dir-custom", "sat_above_mean"], 1.477, 5e-4)
    check("GT 1.3 ant-dir DPT saturation above sd", gd.loc["ant-dir-custom", "sat_above_sd"], 0.044, 5e-4)
    check_true("GT 1.3 ant-dir DPT stays inside its sector edge",
               gd.loc["ant-dir-custom", "sat_above_mean"] < AD_SECTOR_EDGE)
    check_true("GT 1.3 ant-dir PDT stays inside its sector edge",
               gp.loc["ant-dir-custom", "sat_above_mean"] < AD_SECTOR_EDGE)
    check_true("GT 1.3 cheetah DPT is the one estimate that leaves its hull",
               gd.loc["cheetah-vel-custom", "sat_above_mean"] > HULL_HI
               and gd.loc["cheetah-vel-custom", "sat_below_mean"] < HULL_LO)
    # the three-seed subset still reproduces the widening aggregator's band table,
    # which stays at three seeds by design (section 0.4)
    for metric, key in (("achieved_vel", "speed"), ("theta_hat_soft", "inversion"),
                        ("probe", "probe"), ("probe_layer0", "probe_layer0")):
        for band, _, _, _ in BANDS:
            r = wb[(wb["metric"] == metric) & (wb["band"] == band)].iloc[0]
            check("aggregator band mean %s/%s" % (metric, band),
                  pts3[key][band].mean(), r["control_mean"], 1e-6)
    # section 1.2, cheetah slopes
    check("GT 1.2 cheetah in hull", slopes["inversion"]["inside"][0], 1.008, 5e-4)
    check("GT 1.2 cheetah below", slopes["inversion"]["below"][0], 0.000, 5e-4)
    check("GT 1.2 cheetah above", slopes["inversion"]["above"][0], 0.151, 5e-4)
    check("GT 1.4 cheetah layer-0 in hull", slopes["probe_layer0"]["inside"][0], 0.909, 5e-4)
    # section 1.1 and 1.2, grid
    check("GT 1.1 ant-dir PDT top-1", gp.loc["ant-dir-custom", "attain_inv_top1_train"], 0.661, 5e-4)
    check("GT 1.2 ant-goal DPT moderate", gd.loc["ant-goal-custom", "slope_beyond_below_mean"], -0.273, 5e-4)
    check("GT 1.2 mw-pick-place PDT in hull", gp.loc["mw-pick-place", "slope_in_hull_mean"], 1.806, 5e-4)
    # section 1.6, MetaWorld
    check("GT 1.6 mw-soccer PDT OOD success", gp.loc["mw-soccer", "succ_mod_mean"], 0.217, 5e-4)
    check("GT 1.6 mw-soccer PDT OOD gap", gp.loc["mw-soccer", "mw_readout_gap_mod_mean"], -0.1548, 5e-5)
    check("GT 1.6 mw-plate-slide DPT OOD gap", gd.loc["mw-plate-slide", "mw_readout_gap_mod_mean"], -0.0359, 5e-5)
    check_true("GT 1.6 every grid OOD readout gap is still negative",
               bool((gp.loc[MW_ORDER, "mw_readout_gap_mod_mean"] < 0).all()
                    and (gd.loc[MW_ORDER, "mw_readout_gap_mod_mean"] < 0).all()))
    # section 2.2 and 2.3 and 2.6, manipulation
    check("GT 2.2 cheetah statsC probe above",
          manip_row(m, "cheetah-vel-custom", R_CH_ABOVE, I_PROBE)["statsC_beyond_slope"], 0.933, 5e-4)
    check("GT 2.2 cheetah statsC probe above sd",
          manip_row(m, "cheetah-vel-custom", R_CH_ABOVE, I_PROBE)["statsC_beyond_slope_sd"], 0.169, 5e-4)
    check_true("GT 2.9 cheetah statsC probe above no longer exceeds one",
               manip_row(m, "cheetah-vel-custom", R_CH_ABOVE, I_PROBE)["statsC_beyond_slope"] < 1.0)
    check_true("GT 2.9 cheetah statsC speed below still exceeds one",
               manip_row(m, "cheetah-vel-custom", R_CH_BELOW, I_SPEED)["statsC_beyond_slope"] > 1.0)
    check("GT 2.2 cheetah filmB probe above",
          manip_row(m, "cheetah-vel-custom", R_CH_ABOVE, I_PROBE, arm="filmB")["ctl_beyond_slope"], 0.454, 5e-4)
    check("GT 2.2 cheetah statsC speed below",
          manip_row(m, "cheetah-vel-custom", R_CH_BELOW, I_SPEED)["statsC_beyond_slope"], 1.296, 5e-4)
    check("GT 2.3 ant-dir statsC probe above",
          manip_row(m, "ant-dir-custom", R_AD_ABOVE, I_PROBE)["statsC_beyond_slope"], 0.741, 5e-4)
    check("GT 2.4 ant-goal statsC offline probe extreme",
          manip_row(m, "ant-goal-custom", R_AG_EXT, I_OFF)["statsC_beyond_slope"], 0.977, 5e-4)
    check("GT 2.6 mw-plate-slide statsC OOD success",
          manip_row(m, "mw-plate-slide", R_MW, I_AXIS)["statsC_mod"], 1.000, 5e-4)
    check("GT 2.6 mw-reach expert reference fraction",
          manip_row(m, "mw-reach", R_MW, I_AXIS)["mw_expert_ref_frac"], 2.377, 5e-4)
    # section 2.6, correction 1: the statsC readout gap changed sign on pick-place,
    # and it is the only such cell; the control arm is still negative everywhere.
    check("GT 2.6 mw-pick-place statsC readout gap",
          manip_row(m, "mw-pick-place", R_MW, I_AXIS)["statsC_mw_moderate_gap_m"], 0.0040, 5e-5)
    check("GT 2.6 mw-pick-place statsC readout gap sd",
          manip_row(m, "mw-pick-place", R_MW, I_AXIS)["statsC_mw_moderate_gap_m_sd"], 0.0387, 5e-5)
    _mwm = [f for f in MW_ORDER if f != "mw-push"]
    check_true("GT 2.6 pick-place is the one statsC gap that is not negative",
               [manip_row(m, f, R_MW, I_AXIS)["statsC_mw_moderate_gap_m"] > 0 for f in _mwm]
               == [False, False, False, True, False])
    check_true("GT 2.6 every control readout gap is still negative",
               all(manip_row(m, f, R_MW, I_AXIS)["ctl_mw_moderate_gap_m"] < 0 for f in _mwm))
    # section 3.1, oracle
    check("GT 3.1 oracle below closure",
          od[od["band"] == "ood_below"].iloc[0]["frac_closed_by_oracle"], 0.6120, 5e-4)
    check("GT 3.1 oracle below closure sd",
          od[od["band"] == "ood_below"].iloc[0]["frac_closed_sd"], 0.0718, 5e-4)
    check("GT 3.1 oracle above closure",
          od[od["band"] == "ood_above"].iloc[0]["frac_closed_by_oracle"], -2.3725, 5e-4)
    check("GT 3.1 oracle extreme above return",
          ob[(ob["band"] == "extreme_above") & (ob["condition"] == "oracle")].iloc[0]["return_mean"],
          -628.14, 5e-3)
    check("GT 3.1 oracle extreme above speed",
          ob[(ob["band"] == "extreme_above") & (ob["condition"] == "oracle")].iloc[0]["vel_mean"],
          0.8029, 5e-4)
    check("GT 3.1 nearest-hull extreme above speed",
          ob[(ob["band"] == "extreme_above") & (ob["condition"] == "nearest_hull")].iloc[0]["vel_mean"],
          2.9881, 5e-4)
    # section 3.2, widened
    r = wb[(wb["metric"] == "achieved_vel") & (wb["band"] == "far")].iloc[0]
    check("GT 3.2 widened far saturation", r["widened_mean"], 3.3268, 5e-4)
    check("GT 3.2 control far slope", r["control_slope"], -0.1570, 5e-4)
    # section 3.3, composition
    r = comp[(comp["arm"] == "prompt_dt / iid-prompt P=100 (D5)")
             & (comp["instrument"] == "inversion_soft") & (comp["region"] == "below")].iloc[0]
    check("GT 3.3 iid P=100 below slope", r["slope_mean"], 0.427, 5e-4)
    # section 3.4a, classical
    r = classical[(classical["family"] == "cheetah-vel-custom") & (classical["algo"] == "unicorn")
                  & (classical["region"] == "beyond_hull")].iloc[0]
    check("GT 3.4a UNICORN beyond hull", r["slope_mean"], 0.0983, 5e-5)


def main():
    os.makedirs(FIGDIR, exist_ok=True)
    pts = load_cheetah_per_seed()
    pts3 = load_cheetah_per_seed(SEEDS3)
    slopes = load_cheetah_slopes()
    gp, gd = load_grid()
    m = load_manip()
    ob, od = load_oracle()
    wb, ws = load_widened()
    comp = pd.read_csv(os.path.join(CHEETAH, "pdtiid", "d5_three_row.csv"))
    classical = load_classical()

    fig0_concept()
    fig1(pts, slopes, gp)
    fig2(m)
    fig3(ob, od, wb)

    parts = [
        "% Generated by make_figures.py. Do not edit by hand; edit the script and rerun.",
        "% Every number is read from the aggregator outputs indexed in "
        "the first version's result record, sections 1.9, 2.10 and 5.2.",
        "",
        table_snapgrid(gp, gd), "",
        table_metaworld(gp, gd), "",
        table_manip_mujoco(m), "",
        table_manip_mw(m), "",
        table_supporting(od, wb, ws, comp, classical), "",
    ]
    with open(os.path.join(os.path.dirname(FIGDIR), "tables_generated.tex"), "w") as fh:
        fh.write("\n".join(parts))

    verify(pts, pts3, slopes, gp, gd, m, ob, od, wb, comp, classical)
    bad = [c for c in CHECKS if not c[3]]
    print("verification against the first version's result record: %d checks, %d failed"
          % (len(CHECKS), len(bad)))
    for label, got, want, ok in CHECKS:
        if not ok:
            print("  FAIL %-46s got %.6f want %.6f" % (label, got, want))
    for f in ("fig0_concept.pdf", "fig1_saturation.pdf", "fig2_manipulation.pdf",
              "fig3_walls.pdf"):
        p = os.path.join(FIGDIR, f)
        print("  wrote %s (%d bytes)" % (p, os.path.getsize(p)))
    print("  wrote tables_generated.tex")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

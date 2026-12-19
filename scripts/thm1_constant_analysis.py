# Theorem 1 constants from the J(theta, theta') sweep (T4).
#
# Reads  <sweep_root>/seed<k>/J_grid.csv  (scripts/thm1_constant_sweep.py --merge)
# and estimates, per checkpoint seed and then mean +- sd across seeds,
#
#   c        return sharpness of Assumption 4,
#            J*(theta) - J_theta(pi_theta') >= c |theta - theta'| on theta' in
#            H_deltabar. Two references for J*(theta): the surrogate's OWN
#            diagonal J(theta, theta) (ref 'diag') and the SAC expert return
#            (ref 'expert'). Suboptimality L(theta, theta') is read as a
#            function of |theta - theta'| inside small windows (0.5 / 0.75 /
#            1.0) and the LOWER envelope slope is reported: per theta,
#            c_theta = min over the window of L / |theta - theta'|; then c_min and
#            c_median over the train thetas, split by direction (theta' < theta:
#            code slower than the task; theta' > theta: code faster). A
#            least-squares slope through the origin (c_fit) is given as the
#            'typical' slope the lower envelope should be compared with.
#            The same statistic restricted to OOD theta (by band) with theta'
#            in H_deltabar is the sharpness the theorem actually invokes
#            (theta out of hull, theta-hat near the edge).
#   delta_out, rho   out-of-hull slack of Prompt-DT's estimate: band-mean
#            decoded estimate minus the hull edge, outward positive, from the
#            fixed-state readouts (first step t=0, teacher
#            forced) plus the acting readouts (probe, inversion, behavior);
#            rho = delta_out / d(theta) with d = band-mean hull distance
#            (moderate 0.3, extreme 0.8).
#   bound vs measured   c * max{0, d - delta_out} per band against the
#            measured Prompt-DT return loss expert - Prompt-DT (paper few_shot
#            rollouts and the E2 constant-RTG rollouts, 6 seeds), plus the
#            'direct route' of Lemma (return), c * |theta - theta_hat|.
#
# Writes under <out_dir> (default <sweep_root>):
#   thm1_c_long.csv            every (seed, ref, theta_set, window, direction) row
#   thm1_constants.json        all tables as data
#   thm1_constants.md          the tables in markdown, ready for the note
#   fig_thm1_L_heatmap.{png,pdf}
#   fig_thm1_sharpness.{png,pdf}
#   fig_thm1_bound.{png,pdf}
#
#   python scripts/thm1_constant_analysis.py \
#       --sweep_root $HULLSNAP_DATA/rebuttal/analysis/cheetah-vel-custom/thm1_sweep
import argparse
import glob
import json
import os
import re

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.colors as mcolors  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

DATA_ROOT = os.environ.get('HULLSNAP_DATA', 'results')
META = os.path.join(os.environ.get('HULLSNAP_DATASETS', 'data'), 'cheetah-vel-custom/meta.json')
E1_LONG = os.path.join(DATA_ROOT, 'rebuttal/agg/e1_long.csv')
BEH_LONG = os.path.join(DATA_ROOT, 'rebuttal/agg/behavior_long.csv')
PDT_PAPER = os.path.join(DATA_ROOT, 'analysis/cheetah-vel-custom/'
                         'rollouts_pdt_seed{s}_iter100000/rollout_few_shot.json')
PDT_CRTG = os.path.join(DATA_ROOT, 'rebuttal/analysis/cheetah-vel-custom/'
                        'rollouts_pdt_seed{s}_crtg/rollout_few_shot.json')
ORACLE_Z = os.path.join(DATA_ROOT, 'analysis/cheetah-vel-custom/'
                        'oracle_z_statsC_seed{s}_final/oracle_z_summary.csv')

HULL_LO, HULL_HI = 1.1, 3.0
T_STEPS = 200
# band name -> (lo, hi, true mean, hull distance d of the band mean, side,
#               direction of the code error the snap produces)
BANDS = {
    'ext_below': (0.1, 0.5, 0.30, 0.8, 'below', 'code_faster'),
    'mod_below': (0.6, 1.0, 0.80, 0.3, 'below', 'code_faster'),
    'mod_above': (3.1, 3.5, 3.30, 0.3, 'above', 'code_slower'),
    'ext_above': (3.6, 4.0, 3.80, 0.8, 'above', 'code_slower'),
}
BAND_LABEL = {'ext_below': 'ext \u2193 (0.1\u20130.5)', 'mod_below': 'mod \u2193 (0.6\u20131.0)',
              'mod_above': 'mod \u2191 (3.1\u20133.5)', 'ext_above': 'ext \u2191 (3.6\u20134.0)'}
# fixed-state and acting readouts of Prompt-DT's estimate, (file, arm, metric prefix)
READOUTS = [
    ('first_step_t0', E1_LONG, 'e1a_pdt_crtg_t0', 'mean_'),
    ('first_steps_t0_4', E1_LONG, 'e1a_pdt_crtg_t04', 'mean_'),
    ('teacher_forced', E1_LONG, 'e1b_pdt', 'mean_'),
    ('acting_probe', E1_LONG, 'paper_pdt_act', 'mean_'),
    ('acting_inversion', BEH_LONG, 'paper_pdt', 'inversion:mean_'),
    ('acting_behavior', BEH_LONG, 'paper_pdt', 'behavior:mean_'),
]
# the two fixed-state readouts are the ones the bound is quoted with
PRIMARY_READOUTS = ('first_step_t0', 'teacher_forced')

# paper palette (paper/make_figures.py)
RED_PRIMARY, RED_DEEP, ORANGE = '#C0392B', '#922B21', '#E67E22'
AQUA, ASPHALT, BELIZE = '#16A085', '#34495E', '#2980B9'
INK, INK2, MUTED, GRIDC = '#1a1a1a', '#4a4a4a', '#8a8984', '#e3e3e0'
plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'mathtext.fontset': 'dejavusans',
    'font.size': 7.5, 'axes.labelsize': 7.5, 'axes.titlesize': 7.8,
    'xtick.labelsize': 7.0, 'ytick.labelsize': 7.0, 'legend.fontsize': 6.6,
    'legend.frameon': False, 'axes.labelcolor': INK, 'text.color': INK,
    'axes.edgecolor': INK2, 'axes.linewidth': 0.6, 'xtick.color': INK2,
    'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False,
    'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'lines.linewidth': 1.1,
    'figure.facecolor': 'white', 'axes.facecolor': 'white',
    'pdf.fonttype': 42, 'ps.fonttype': 42,
})
TEXTWIDTH = 5.5


def band_of(theta):
    for b, (lo, hi, *_rest) in BANDS.items():
        if lo - 1e-6 <= theta <= hi + 1e-6:
            return b
    return 'train' if HULL_LO - 1e-6 <= theta <= HULL_HI + 1e-6 else None


def msd(x):
    x = np.asarray([v for v in x if np.isfinite(v)], dtype=float)
    if len(x) == 0:
        return float('nan'), float('nan'), 0
    return float(x.mean()), float(x.std(ddof=1)) if len(x) > 1 else 0.0, int(len(x))


def fmt(m, s=None, nd=1):
    if s is None or not np.isfinite(s):
        return f'{m:.{nd}f}'
    return f'{m:.{nd}f} \u00b1 {s:.{nd}f}'


# ---------------------------------------------------------------------------
# load
# ---------------------------------------------------------------------------
def load_grids(sweep_root):
    grids = {}
    for d in sorted(glob.glob(os.path.join(sweep_root, 'seed*'))):
        m = re.fullmatch(r'seed(\d+)', os.path.basename(d))
        f = os.path.join(d, 'J_grid.csv')
        if not m or not os.path.exists(f):
            continue
        df = pd.read_csv(f)
        thetas = np.sort(df['theta'].unique())
        codes = np.sort(df['theta_code'].unique())
        J = df.pivot(index='theta', columns='theta_code', values='return_mean')
        J = J.reindex(index=thetas, columns=codes)
        V = df.pivot(index='theta', columns='theta_code', values='vel_steady_mean')
        V = V.reindex(index=thetas, columns=codes)
        if J.isna().any().any():
            print(f'WARNING: seed {m.group(1)} grid incomplete '
                  f'({int(J.isna().sum().sum())} empty cells)')
        grids[int(m.group(1))] = {'thetas': thetas, 'codes': codes,
                                  'J': J.to_numpy(), 'V': V.to_numpy(),
                                  'n_ep': int(df['n_ep'].min())}
    if not grids:
        raise SystemExit(f'no seed*/J_grid.csv under {sweep_root}')
    return grids


def load_expert():
    meta = json.load(open(META))
    th = np.linspace(0.1, 4.0, 40)
    exp = np.array([meta['rtg_target_per_task'][str(i)] for i in range(40)])
    return th, exp


def load_readouts():
    """seed-level band-mean estimates of Prompt-DT's theta-hat per readout."""
    out = {}
    frames = {E1_LONG: pd.read_csv(E1_LONG), BEH_LONG: pd.read_csv(BEH_LONG)}
    for name, path, arm, prefix in READOUTS:
        df = frames[path]
        df = df[(df['family'] == 'cheetah-vel-custom') & (df['arm'] == arm)]
        rows = {}
        for b in BANDS:
            key = f'{prefix}{b.replace("ext", "extreme").replace("mod", "moderate")}'
            sub = df[df['metric'] == key].sort_values('seed')
            rows[b] = {int(s): float(v) for s, v in zip(sub['seed'], sub['value'])}
        out[name] = rows
    return out


def load_pdt_losses(th, exp):
    """expert - Prompt-DT per band and seed, two rollout sets."""
    out = {}
    for name, pat in (('paper_few_shot', PDT_PAPER), ('e2_constant_rtg', PDT_CRTG)):
        per_band = {b: {} for b in list(BANDS) + ['train']}
        for s in range(6):
            p = pat.format(s=s)
            if not os.path.exists(p):
                continue
            r = json.load(open(p))['per_task_return_mean']
            r = np.array([r[str(i)] for i in range(40)])
            for b in per_band:
                ids = [i for i in range(40) if band_of(th[i]) == b]
                per_band[b][s] = float(np.mean(exp[ids] - r[ids]))
        out[name] = per_band
    return out


# ---------------------------------------------------------------------------
# sharpness
# ---------------------------------------------------------------------------
def diag_of(th, codes, J):
    """J(theta, theta): the code column that IS the task theta (strict match,
    NaN otherwise so an incomplete grid cannot pose as the diagonal)."""
    out = np.full(len(th), np.nan)
    for i, t in enumerate(th):
        j = int(np.argmin(np.abs(codes - t)))
        if abs(codes[j] - t) < 1e-6:
            out[i] = J[i, j]
    return out


def sharpness_per_theta(seed, g, exp, windows, delta_bar):
    """per (theta, ref, window, direction): lower-envelope slope c_theta =
    min L / |theta - theta'| and the through-origin LS slope, over the codes
    theta' in H_deltabar with 0 < |theta - theta'| <= window. For OOD theta the
    window is ignored (the theorem pairs theta with every theta' in H_deltabar)."""
    th, codes, J = g['thetas'], g['codes'], g['J']
    refs = {'diag': diag_of(th, codes, J), 'expert': exp}
    in_hdelta = (codes >= HULL_LO - delta_bar - 1e-9) & (codes <= HULL_HI + delta_bar + 1e-9)
    rows, points = [], []
    for ref, Jstar in refs.items():
        L = Jstar[:, None] - J
        D = codes[None, :] - th[:, None]
        for i, t in enumerate(th):
            band = band_of(t)
            for w in windows:
                for direction in ('code_slower', 'code_faster', 'both'):
                    if direction == 'code_slower':
                        dmask = D[i] < -1e-9
                    elif direction == 'code_faster':
                        dmask = D[i] > 1e-9
                    else:
                        dmask = np.abs(D[i]) > 1e-9
                    m = dmask & in_hdelta
                    if band == 'train':
                        m &= np.abs(D[i]) <= w + 1e-9
                    if not m.any() or not np.isfinite(Jstar[i]):
                        continue
                    dd, ll = np.abs(D[i][m]), L[i][m]
                    rows.append({'seed': seed, 'ref': ref, 'theta': float(t), 'band': band,
                                 'window': w, 'direction': direction, 'n_points': int(m.sum()),
                                 'c_theta': float(np.min(ll / dd)),
                                 'c_fit_theta': float((ll * dd).sum() / (dd * dd).sum()),
                                 'n_L_negative': int((ll < 0).sum())})
                    for d_, l_ in zip(dd, ll):
                        points.append({'seed': seed, 'ref': ref, 'theta': float(t), 'band': band,
                                       'window': w, 'direction': direction,
                                       'abs_delta': float(d_), 'L': float(l_), 'slope': float(l_ / d_)})
    return rows, points


def aggregate_sharpness(per_theta, points):
    """seed-level c statistics over theta sets: train, each OOD band, all_ev."""
    pt = pd.DataFrame(per_theta)
    pp = pd.DataFrame(points)
    sets = {'train': ['train'], 'all_ev': ['train'] + list(BANDS)}
    for b in BANDS:
        sets[b] = [b]
    rows = []
    for (seed, ref, w, direction), sub in pt.groupby(['seed', 'ref', 'window', 'direction']):
        psub = pp[(pp['seed'] == seed) & (pp['ref'] == ref) & (pp['window'] == w) & (pp['direction'] == direction)]
        for tset, bands in sets.items():
            x = sub[sub['band'].isin(bands)]
            q = psub[psub['band'].isin(bands)]
            if not len(x):
                continue
            rows.append({'seed': seed, 'ref': ref, 'theta_set': tset, 'window': w, 'direction': direction,
                         'n_theta': int(len(x)), 'n_points': int(x['n_points'].sum()),
                         'frac_L_negative': float(x['n_L_negative'].sum() / x['n_points'].sum()),
                         'c_min': float(x['c_theta'].min()), 'c_median': float(x['c_theta'].median()),
                         'c_max': float(x['c_theta'].max()),
                         'c_q10': float(np.percentile(q['slope'], 10)) if len(q) else float('nan'),
                         'c_min_far': (float(q.loc[q['abs_delta'] >= 0.3 - 1e-9, 'slope'].min())
                                       if (q['abs_delta'] >= 0.3 - 1e-9).any() else float('nan')),
                         'c_fit_median': float(x['c_fit_theta'].median()),
                         'c_fit_min': float(x['c_fit_theta'].min())})
    return pd.DataFrame(rows), pt, pp


def slack_rows(readouts):
    rows = []
    for name, bands in readouts.items():
        for b, (lo, hi, true_mean, d, side, _dir) in BANDS.items():
            for s, est in bands[b].items():
                excess = (HULL_LO - est) if side == 'below' else (est - HULL_HI)
                rows.append({'readout': name, 'band': b, 'seed': s, 'theta_hat': est,
                             'true_mean': true_mean, 'd': d,
                             'delta_out_raw': excess, 'delta_out': max(0.0, excess),
                             'rho_raw': excess / d, 'rho': max(0.0, excess) / d,
                             'err_direct': abs(true_mean - est)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------------
def finish(fig, out_dir, name):
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(out_dir, name + '.pdf'))
    fig.savefig(os.path.join(out_dir, name + '.png'), dpi=300)
    plt.close(fig)


def fig_heatmap(grids, exp, out_dir):
    seeds = sorted(grids)
    th, codes = grids[seeds[0]]['thetas'], grids[seeds[0]]['codes']
    J = np.mean([grids[s]['J'] for s in seeds], axis=0)
    diag = diag_of(th, codes, J)
    L_diag = diag[:, None] - J
    L_exp = exp[:, None] - J
    fig, axes = plt.subplots(1, 2, figsize=(TEXTWIDTH, 2.55))
    cmap = mcolors.LinearSegmentedColormap.from_list(
        'div', [BELIZE, '#ffffff', RED_DEEP])
    for ax, L, title in ((axes[0], L_diag, r'$L = J(\theta,\theta) - J(\theta,\theta^\prime)$'),
                         (axes[1], L_exp, r'$L^\star = J^\star(\theta) - J(\theta,\theta^\prime)$')):
        vmax = 150.0
        norm = mcolors.TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
        im = ax.imshow(L, origin='lower', aspect='auto', cmap=cmap, norm=norm,
                       extent=[codes[0] - 0.05, codes[-1] + 0.05, th[0] - 0.05, th[-1] + 0.05])
        for v in (HULL_LO, HULL_HI):
            ax.axvline(v, color=INK2, lw=0.6, ls=(0, (2, 2)))
            ax.axhline(v, color=INK2, lw=0.6, ls=(0, (2, 2)))
        ax.plot([th[0], th[-1]], [th[0], th[-1]], color=INK, lw=0.5, alpha=0.6)
        ax.set_xlabel(r"code $\theta^\prime$ (m/s)")
        ax.set_title(title, fontsize=7.5)
        ax.set_xticks([0.5, 1.1, 2.0, 3.0, 3.5, 4.0])
        ax.set_yticks([0.5, 1.1, 2.0, 3.0, 3.5, 4.0])
        ax.spines['top'].set_visible(True)
        ax.spines['right'].set_visible(True)
    axes[0].set_ylabel(r'task $\theta$ (m/s)')
    axes[1].set_yticklabels([])
    cb = fig.colorbar(im, ax=axes, fraction=0.03, pad=0.02, extend='both')
    cb.set_label('return lost to the wrong code (clipped at \u00b1150)', fontsize=7)
    cb.outline.set_linewidth(0.5)
    axes[0].text(0.02, 0.98, f'statsC, {len(seeds)} seeds, {grids[seeds[0]]["n_ep"]} ep/cell',
                 transform=axes[0].transAxes, ha='left', va='top', fontsize=6.3, color=INK2)
    fig.subplots_adjust(left=0.09, right=0.86, bottom=0.17, top=0.9, wspace=0.08)
    fig.savefig(os.path.join(out_dir, 'fig_thm1_L_heatmap.pdf'))
    fig.savefig(os.path.join(out_dir, 'fig_thm1_L_heatmap.png'), dpi=300)
    plt.close(fig)


def fig_sharpness(grids, exp, c_table, out_dir, delta_bar):
    seeds = sorted(grids)
    th, codes = grids[seeds[0]]['thetas'], grids[seeds[0]]['codes']
    Js = np.stack([grids[s]['J'] for s in seeds])
    J = Js.mean(0)
    diag = diag_of(th, codes, J)
    L = diag[:, None] - J
    show = [1.1, 1.5, 2.0, 2.5, 3.0]
    ramp = ['#F5B7B1', '#E6918B', '#D16A62', '#B8433A', RED_DEEP]
    fig, axes = plt.subplots(1, 2, figsize=(TEXTWIDTH, 2.35), sharey=True)
    for ax, direction, title in ((axes[0], 'code_slower', r"code slower than the task ($\theta^\prime < \theta$)"),
                                 (axes[1], 'code_faster', r"code faster than the task ($\theta^\prime > \theta$)")):
        for t, col in zip(show, ramp):
            i = int(np.argmin(np.abs(th - t)))
            D = codes - th[i]
            m = (D < -1e-9) if direction == 'code_slower' else (D > 1e-9)
            m &= (codes >= HULL_LO - delta_bar - 1e-9) & (codes <= HULL_HI + delta_bar + 1e-9)
            if not m.any():
                continue
            x, y = np.abs(D[m]), L[i][m]
            o = np.argsort(x)
            ax.plot(x[o], y[o], color=col, lw=1.1, marker='o', ms=2.2, mew=0)
            ax.annotate(f'{th[i]:.1f}', (x[o][-1], y[o][-1]), xytext=(3, 0),
                        textcoords='offset points', fontsize=6.3, color=col, va='center')
        xs = np.linspace(0, 1.0, 2)
        ax.plot(xs, T_STEPS * xs, color=MUTED, lw=0.8, ls=(0, (3, 2)))
        ax.annotate(f'ideal tracker, slope {T_STEPS}', (0.62, T_STEPS * 0.62), xytext=(-6, 10),
                    textcoords='offset points', fontsize=6.3, color=MUTED, ha='right', rotation=38)
        row = c_table[(c_table['ref'] == 'diag') & (c_table['theta_set'] == 'train') &
                      (c_table['window'] == 1.0) & (c_table['direction'] == direction)]
        if len(row):
            cq10, cmed = float(row['c_q10_mean'].iloc[0]), float(row['c_median_mean'].iloc[0])
            ax.plot(xs, cmed * xs, color=INK2, lw=0.8)
            ax.plot(xs, cq10 * xs, color=INK2, lw=0.8, ls=(0, (1, 1.5)))
            hi, lo = max(cmed, cq10), min(cmed, cq10)
            hi_lab = 'median' if cmed >= cq10 else 'q10'
            lo_lab = 'q10' if hi_lab == 'median' else 'median'
            ax.annotate(f'$c_{{{hi_lab}}}$ = {hi:.0f}', (1.0, hi), xytext=(3, 5),
                        textcoords='offset points', fontsize=6.3, color=INK2, ha='left', va='center')
            ax.annotate(f'$c_{{{lo_lab}}}$ = {lo:.0f}', (1.0, lo), xytext=(3, -6),
                        textcoords='offset points', fontsize=6.3, color=INK2, ha='left', va='center')
        ax.set_title(title, fontsize=7.5)
        ax.set_xlabel(r'$|\theta - \theta^\prime|$ (m/s)')
        ax.set_xlim(0, 1.32)
        ax.grid(True, axis='y', color=GRIDC, lw=0.5)
        ax.set_axisbelow(True)
        ax.axhline(0, color=INK2, lw=0.5)
    axes[0].set_ylabel(r'$L(\theta,\theta^\prime)$, return')
    axes[0].set_ylim(-20, 230)
    handles = [Line2D([0], [0], color=c, lw=1.1, marker='o', ms=2.2, mew=0) for c in ramp]
    axes[1].legend(handles, [rf'$\theta$ = {t:.1f}' for t in show], loc='upper left',
                   title='train task', title_fontsize=6.6, ncol=1)
    finish(fig, out_dir, 'fig_thm1_sharpness')


def fig_bound(bound_table, out_dir):
    bands = ['ext_below', 'mod_below', 'mod_above', 'ext_above']
    fig, ax = plt.subplots(figsize=(TEXTWIDTH, 2.3))
    x = np.arange(len(bands))
    w = 0.17
    series = [
        ('measured_paper', 'measured loss, Prompt-DT (expert \u2212 return)', ASPHALT),
        ('bound_cmed_t0', r'floor $c_{median}\,(d-\delta_{out})$, first-step readout', RED_PRIMARY),
        ('bound_cmed_tf', r'floor $c_{median}\,(d-\delta_{out})$, teacher-forced', ORANGE),
        ('bound_cq10_t0', r'floor $c_{q10}\,(d-\delta_{out})$, first-step readout', '#E6918B'),
    ]
    for k, (key, label, col) in enumerate(series):
        vals = [bound_table[b][key][0] for b in bands]
        errs = [bound_table[b][key][1] if np.isfinite(bound_table[b][key][1]) else 0 for b in bands]
        ax.bar(x + (k - 1.5) * w, vals, width=w * 0.92, color=col, label=label,
               yerr=errs, error_kw={'elinewidth': 0.6, 'capsize': 1.5, 'ecolor': INK2})
        for xi, v, e in zip(x + (k - 1.5) * w, vals, errs):
            ax.annotate(f'{v:.0f}', (xi, v + e), xytext=(0, 2), textcoords='offset points',
                        ha='center', va='bottom', fontsize=5.8, color=INK2)
    ax.set_xticks(x)
    ax.set_xticklabels([BAND_LABEL[b] for b in bands])
    ax.set_ylabel('return')
    ax.grid(True, axis='y', color=GRIDC, lw=0.5)
    ax.set_axisbelow(True)
    ax.legend(loc='upper center', ncol=2, fontsize=6.0)
    ax.set_ylim(0, max(bound_table[b]['measured_paper'][0] for b in bands) * 1.55)
    finish(fig, out_dir, 'fig_thm1_bound')


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main(args):
    out_dir = args.out_dir or args.sweep_root
    os.makedirs(out_dir, exist_ok=True)
    windows = [float(v) for v in args.windows.split(',')]
    grids = load_grids(args.sweep_root)
    seeds = sorted(grids)
    th, exp = load_expert()
    for s in seeds:
        assert np.allclose(grids[s]['thetas'], th), f'seed {s}: theta grid differs from manifest'
    readouts = load_readouts()
    pdt_loss = load_pdt_losses(th, exp)
    md = []

    # ---- 0. sanity: diagonal and nearest-hull vs oracle_z_eval -----------
    san = []
    for s in seeds:
        p = ORACLE_Z.format(s=s)
        if not os.path.exists(p):
            continue
        oz = pd.read_csv(p)
        g = grids[s]
        codes, J = g['codes'], g['J']
        for cond in ('oracle', 'nearest_hull'):
            sub = oz[oz['condition'] == cond]
            diffs = []
            for _, r in sub.iterrows():
                i = int(r['task_id'])
                tz = float(r['theta_z'])
                j = int(np.argmin(np.abs(codes - tz)))
                if abs(codes[j] - tz) > 1e-6:
                    continue
                diffs.append(J[i, j] - float(r['return_mean']))
            diffs = np.array(diffs)
            san.append({'seed': s, 'condition': cond, 'n_tasks': len(diffs),
                        'mean_abs_diff': float(np.abs(diffs).mean()),
                        'max_abs_diff': float(np.abs(diffs).max()),
                        'mean_diff': float(diffs.mean())})
    san = pd.DataFrame(san)
    md.append('## 0. Reproduction check: sweep grid against oracle_z_eval (same checkpoint, same env seed)\n')
    md.append('| seed | condition | tasks | mean \\|diff\\| | max \\|diff\\| | mean diff |\n|---|---|---|---|---|---|')
    for _, r in san.iterrows():
        md.append(f"| {r['seed']} | {r['condition']} | {r['n_tasks']} | {r['mean_abs_diff']:.2f} "
                  f"| {r['max_abs_diff']:.2f} | {r['mean_diff']:+.2f} |")
    md.append('')

    # ---- 1. sharpness c ---------------------------------------------------
    per_theta, points = [], []
    for s in seeds:
        r_, p_ = sharpness_per_theta(s, grids[s], exp, windows, args.delta_bar)
        per_theta += r_
        points += p_
    c_long, c_per_theta, c_points = aggregate_sharpness(per_theta, points)
    c_long.to_csv(os.path.join(out_dir, 'thm1_c_long.csv'), index=False)
    c_per_theta.to_csv(os.path.join(out_dir, 'thm1_c_per_theta.csv'), index=False)
    agg = c_long.groupby(['ref', 'theta_set', 'window', 'direction'])
    c_table = agg.agg(
        n_seeds=('seed', 'nunique'),
        c_min_mean=('c_min', 'mean'), c_min_sd=('c_min', lambda x: x.std(ddof=1) if len(x) > 1 else 0),
        c_min_pooled=('c_min', 'min'),
        c_median_mean=('c_median', 'mean'),
        c_median_sd=('c_median', lambda x: x.std(ddof=1) if len(x) > 1 else 0),
        c_fit_mean=('c_fit_median', 'mean'),
        c_fit_sd=('c_fit_median', lambda x: x.std(ddof=1) if len(x) > 1 else 0),
        c_q10_mean=('c_q10', 'mean'), c_q10_sd=('c_q10', lambda x: x.std(ddof=1) if len(x) > 1 else 0),
        c_min_far_mean=('c_min_far', 'mean'), c_min_far_sd=('c_min_far', lambda x: x.std(ddof=1) if len(x) > 1 else 0),
        c_min_far_pooled=('c_min_far', 'min'),
        frac_neg=('frac_L_negative', 'mean'), n_points=('n_points', 'first'),
    ).reset_index()

    md.append(f'## 1. return sharpness c (statsC surrogate policy, {len(seeds)} seeds, '
              f'theta\' in H_deltabar with deltabar = {args.delta_bar})\n')
    md.append('c_theta = min over the window of L / |theta - theta\'| (per-theta lower envelope); '
              'c_min / c_median = min / median over the 20 train theta; c_fit = median over theta of the '
              'through-origin least-squares slope. Units: return per m/s (ideal tracker = 200).\n')
    for ref in ('diag', 'expert'):
        md.append(f'### 1.{1 if ref == "diag" else 2} reference = '
                  f'{"J(theta, theta) (surrogate diagonal)" if ref == "diag" else "J*(theta) (SAC expert)"}, train theta\n')
        md.append('| window | direction | c_min (mean \u00b1 sd) | c_min pooled | c_min, \\|\u0394\\| \u2265 0.3 (mean \u00b1 sd) | c_q10 (mean \u00b1 sd) | c_median (mean \u00b1 sd) | c_fit (mean \u00b1 sd) | L<0 fraction |\n|---|---|---|---|---|---|---|---|---|')
        sub = c_table[(c_table['ref'] == ref) & (c_table['theta_set'] == 'train')]
        for _, r in sub.iterrows():
            md.append(f"| {r['window']:.2f} | {r['direction']} | {fmt(r['c_min_mean'], r['c_min_sd'])} "
                      f"| {r['c_min_pooled']:.1f} | {fmt(r['c_min_far_mean'], r['c_min_far_sd'])} | {fmt(r['c_q10_mean'], r['c_q10_sd'])} "
                      f"| {fmt(r['c_median_mean'], r['c_median_sd'])} "
                      f"| {fmt(r['c_fit_mean'], r['c_fit_sd'])} | {r['frac_neg']:.3f} |")
        md.append('')
    md.append('### 1.3 per-seed, reference = diag, window 1.0 (train theta)\n')
    md.append('| seed | direction | c_min | c_median | c_fit |\n|---|---|---|---|---|')
    sub = c_long[(c_long['ref'] == 'diag') & (c_long['theta_set'] == 'train') & (c_long['window'] == 1.0)]
    for _, r in sub.sort_values(['direction', 'seed']).iterrows():
        md.append(f"| {r['seed']} | {r['direction']} | {r['c_min']:.1f} | {r['c_median']:.1f} | {r['c_fit_median']:.1f} |")
    md.append('')
    md.append('### 1.4 OOD theta, theta\' over all of H_deltabar (the pairing the theorem uses), reference = expert\n')
    md.append('| theta set | direction | c_min (mean \u00b1 sd) | c_min, \\|\u0394\\| \u2265 0.3 (mean \u00b1 sd) | c_q10 (mean \u00b1 sd) | c_median (mean \u00b1 sd) | c_fit (mean \u00b1 sd) | L<0 fraction |\n|---|---|---|---|---|---|---|---|')
    for b in list(BANDS) + ['all_ev']:
        sub = c_table[(c_table['ref'] == 'expert') & (c_table['theta_set'] == b) & (c_table['window'] == 1.0)]
        if b in BANDS:
            # only the direction the snap produces in that band (the other side
            # pairs theta with one or two near-edge codes and is not what the
            # theorem uses) plus the pooled 'both'
            sub = sub[sub['direction'].isin((BANDS[b][5], 'both'))]
        for _, r in sub.iterrows():
            md.append(f"| {BAND_LABEL.get(b, 'all 40 tasks (train: window 1.0)')} | {r['direction']} | {fmt(r['c_min_mean'], r['c_min_sd'])} "
                      f"| {fmt(r['c_min_far_mean'], r['c_min_far_sd'])} | {fmt(r['c_q10_mean'], r['c_q10_sd'])} "
                      f"| {fmt(r['c_median_mean'], r['c_median_sd'])} | {fmt(r['c_fit_mean'], r['c_fit_sd'])} | {r['frac_neg']:.3f} |")
    md.append('')

    # ---- 2. slack delta_out, rho -------------------------------------------
    sl = slack_rows(readouts)
    sl.to_csv(os.path.join(out_dir, 'thm1_slack_long.csv'), index=False)
    sl_agg = sl.groupby(['readout', 'band']).agg(
        theta_hat_mean=('theta_hat', 'mean'), theta_hat_sd=('theta_hat', lambda x: x.std(ddof=1)),
        delta_raw_mean=('delta_out_raw', 'mean'), delta_raw_sd=('delta_out_raw', lambda x: x.std(ddof=1)),
        delta_raw_max=('delta_out_raw', 'max'),
        delta_mean=('delta_out', 'mean'), rho_raw_mean=('rho_raw', 'mean'),
        rho_raw_sd=('rho_raw', lambda x: x.std(ddof=1)), rho_mean=('rho', 'mean'),
        rho_max=('rho_raw', 'max'), err_mean=('err_direct', 'mean'),
        err_sd=('err_direct', lambda x: x.std(ddof=1)), n=('seed', 'nunique')).reset_index()
    md.append('## 2. Out-of-hull slack delta_out of the Prompt-DT estimate, and the proportional slack rho (6 seeds)\n')
    md.append('delta_out = band-mean estimate minus the hull edge, outward positive (negative = the estimate '
              'sits inside the hull); rho = delta_out / d with d = 0.3 (moderate) / 0.8 (extreme). '
              '"max" is the worst seed (closest to the supremum the assumption asks for). '
              '|theta - theta_hat| is the direct-route error of Lemma (return).\n')
    md.append('| readout | band | theta_hat (mean \u00b1 sd) | delta_out (mean \u00b1 sd) | delta_out max | rho (mean \u00b1 sd) | rho max | \\|theta \u2212 theta_hat\\| |\n|---|---|---|---|---|---|---|---|')
    for name, *_ in READOUTS:
        for b in BANDS:
            r = sl_agg[(sl_agg['readout'] == name) & (sl_agg['band'] == b)]
            if not len(r):
                continue
            r = r.iloc[0]
            md.append(f"| {name} | {BAND_LABEL[b]} | {fmt(r['theta_hat_mean'], r['theta_hat_sd'], 2)} "
                      f"| {fmt(r['delta_raw_mean'], r['delta_raw_sd'], 3)} | {r['delta_raw_max']:+.3f} "
                      f"| {fmt(r['rho_raw_mean'], r['rho_raw_sd'], 2)} | {r['rho_max']:+.2f} "
                      f"| {fmt(r['err_mean'], r['err_sd'], 2)} |")
    md.append('')

    # ---- 3. bound vs measured ------------------------------------------------
    def c_of(direction, stat, ref='diag', window=1.0):
        r = c_table[(c_table['ref'] == ref) & (c_table['theta_set'] == 'train') &
                    (c_table['window'] == window) & (c_table['direction'] == direction)].iloc[0]
        return float(r[f'{stat}_mean']), float(r[f'{stat}_sd'])

    bound_table = {}
    md.append('## 3. The lower bound of Eq. (1) against the measured Prompt-DT loss (per band, return units)\n')
    md.append('c is taken from the train-theta lower envelope (ref diag, window 1.0) in the direction the snap '
              'produces: below the hull the estimate is FASTER than the task (theta\' > theta), above it is '
              'SLOWER (theta\' < theta). Floor = c * max{0, d - delta_out} with the seed-mean delta_out of the '
              'named readout (negative delta_out clipped to 0); direct = c * |theta - theta_hat| (Lemma, return). '
              'Measured = expert - Prompt-DT return, 6 seeds. c_implied = measured / max{0, d - delta_out}: '
              'the sharpness Prompt-DT itself exhibits.\n')
    md.append('| band | d | measured (paper) | measured (E2 cRTG) | floor c_med, t0 | floor c_med, TF | floor c_q10, t0 | floor c_min(\\|\u0394\\|\u22650.3), t0 | floor c_min, t0 | direct c_med, t0 | floor / measured (c_med, t0) | c_implied (t0) |\n|---|---|---|---|---|---|---|---|---|---|---|---|')
    for b, (lo, hi, true_mean, d, side, direction) in BANDS.items():
        cmed, cmed_sd = c_of(direction, 'c_median')
        cmin, cmin_sd = c_of(direction, 'c_min')
        cq10, cq10_sd = c_of(direction, 'c_q10')
        cfar, cfar_sd = c_of(direction, 'c_min_far')
        meas_p = msd(list(pdt_loss['paper_few_shot'][b].values()))
        meas_c = msd(list(pdt_loss['e2_constant_rtg'][b].values()))
        ent = {'d': d, 'direction': direction, 'c_median': (cmed, cmed_sd), 'c_min': (cmin, cmin_sd),
               'measured_paper': meas_p, 'measured_crtg': meas_c}
        for tag, name in (('t0', 'first_step_t0'), ('tf', 'teacher_forced')):
            r = sl_agg[(sl_agg['readout'] == name) & (sl_agg['band'] == b)].iloc[0]
            gap = max(0.0, d - float(r['delta_mean']))
            # per-seed floor: pair c of seed k with delta_out of seed k (both 6 seeds)
            per_seed = []
            for s in seeds:
                cs = c_long[(c_long['seed'] == s) & (c_long['ref'] == 'diag') & (c_long['theta_set'] == 'train') &
                            (c_long['window'] == 1.0) & (c_long['direction'] == direction)]
                ds = sl[(sl['readout'] == name) & (sl['band'] == b) & (sl['seed'] == s)]
                if len(cs) and len(ds):
                    per_seed.append(float(cs['c_median'].iloc[0]) * max(0.0, d - float(ds['delta_out'].iloc[0])))
            ent[f'gap_{tag}'] = gap
            ent[f'bound_cmed_{tag}'] = msd(per_seed) if per_seed else (cmed * gap, float('nan'), 0)
            ent[f'bound_cmin_{tag}'] = (cmin * gap, cmin_sd * gap, len(seeds))
            ent[f'bound_cq10_{tag}'] = (cq10 * gap, cq10_sd * gap, len(seeds))
            ent[f'bound_cfar_{tag}'] = (cfar * gap, cfar_sd * gap, len(seeds))
            ent[f'direct_cmed_{tag}'] = (cmed * float(r['err_mean']), cmed_sd * float(r['err_mean']), len(seeds))
            ent[f'c_implied_{tag}'] = (meas_p[0] / gap if gap > 0 else float('nan'))
        bound_table[b] = ent
        ratio = ent['bound_cmed_t0'][0] / meas_p[0] if meas_p[0] else float('nan')
        md.append(f"| {BAND_LABEL[b]} | {d:.1f} | {fmt(*meas_p[:2])} | {fmt(*meas_c[:2])} "
                  f"| {fmt(*ent['bound_cmed_t0'][:2])} | {fmt(*ent['bound_cmed_tf'][:2])} "
                  f"| {fmt(*ent['bound_cq10_t0'][:2])} | {fmt(*ent['bound_cfar_t0'][:2])} "
                  f"| {fmt(*ent['bound_cmin_t0'][:2])} | {fmt(*ent['direct_cmed_t0'][:2])} "
                  f"| {ratio:.2f} | {ent['c_implied_t0']:.0f} |")
    md.append('')
    md.append('c used per direction (train theta, ref diag, window 1.0): '
              f"code_faster (below-hull bands) c_median {fmt(*c_of('code_faster', 'c_median'))}, "
              f"c_q10 {fmt(*c_of('code_faster', 'c_q10'))}, c_min(|\u0394|\u22650.3) {fmt(*c_of('code_faster', 'c_min_far'))}, "
              f"c_min {fmt(*c_of('code_faster', 'c_min'))}; "
              f"code_slower (above-hull bands) c_median {fmt(*c_of('code_slower', 'c_median'))}, "
              f"c_q10 {fmt(*c_of('code_slower', 'c_q10'))}, c_min(|\u0394|\u22650.3) {fmt(*c_of('code_slower', 'c_min_far'))}, "
              f"c_min {fmt(*c_of('code_slower', 'c_min'))}.\n")

    # ---- 4. surrogate's own snap loss (nearest-hull code) for context -------
    md.append('## 4. For reference: the band loss of the surrogate policy itself (from the sweep, expert reference)\n')
    md.append('| band | J*(theta) \u2212 J(theta, theta) (own code) | J*(theta) \u2212 J(theta, edge) (snapped code) | Prompt-DT measured |\n|---|---|---|---|')
    own_tbl, snap_tbl = {}, {}
    for b, (lo, hi, true_mean, d, side, direction) in BANDS.items():
        idx = [i for i in range(40) if band_of(th[i]) == b]
        edge = HULL_LO if side == 'below' else HULL_HI
        own, snap = [], []
        for s in seeds:
            g = grids[s]
            j_edge = int(np.argmin(np.abs(g['codes'] - edge)))
            dg = diag_of(th, g['codes'], g['J'])
            own.append(float(np.mean([exp[i] - dg[i] for i in idx])))
            snap.append(float(np.mean([exp[i] - g['J'][i, j_edge] for i in idx])))
        own_tbl[b], snap_tbl[b] = msd(own), msd(snap)
        md.append(f"| {BAND_LABEL[b]} | {fmt(*own_tbl[b][:2])} | {fmt(*snap_tbl[b][:2])} "
                  f"| {fmt(*msd(list(pdt_loss['paper_few_shot'][b].values()))[:2])} |")
    md.append('')

    with open(os.path.join(out_dir, 'thm1_constants.md'), 'w') as f:
        f.write('\n'.join(md))
    out = {
        'seeds': seeds, 'episodes_per_cell': {s: grids[s]['n_ep'] for s in seeds},
        'delta_bar': args.delta_bar, 'windows': windows,
        'sanity_vs_oracle_z': san.to_dict(orient='records'),
        'c_table': c_table.to_dict(orient='records'),
        'slack_table': sl_agg.to_dict(orient='records'),
        'bound_table': bound_table,
        'pdt_loss_by_band': {k: {b: msd(list(v[b].values())) for b in v} for k, v in pdt_loss.items()},
        'surrogate_own_loss': own_tbl, 'surrogate_snapped_loss': snap_tbl,
    }
    with open(os.path.join(out_dir, 'thm1_constants.json'), 'w') as f:
        json.dump(out, f, indent=2, default=float)

    fig_heatmap(grids, exp, out_dir)
    fig_sharpness(grids, exp, c_table, out_dir, args.delta_bar)
    fig_bound(bound_table, out_dir)
    print('\n'.join(md))
    print(f'wrote thm1_constants.{{md,json}}, thm1_c_long.csv, thm1_slack_long.csv, fig_thm1_*.{{png,pdf}} -> {out_dir}')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--sweep_root', type=str,
                   default=os.path.join(DATA_ROOT, 'rebuttal/analysis/cheetah-vel-custom/thm1_sweep'))
    p.add_argument('--out_dir', type=str, default=None)
    p.add_argument('--windows', type=str, default='0.5,0.75,1.0')
    p.add_argument('--delta_bar', type=float, default=0.2,
                   help='H_deltabar half-width beyond the hull for admissible theta-prime')
    main(p.parse_args())

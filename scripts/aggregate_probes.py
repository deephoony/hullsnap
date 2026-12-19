#!/usr/bin/env python
"""E1/E2 aggregation: fixed-state / first-step / teacher-forced
probe readouts across 14 families x seeds, side by side with the paper's acting probe.

Every arm is a probe_rollout.py CSV family; the table reports, per family and arm,
with mean +- sd across seeds (n):
  cv_r2        headline-layer task-level CV R^2 on train tasks (gate 0.70)
  l0_r2        layer-0 (input) CV R^2 control
  in_slope     in-hull slope (1-D/circular: OLS on train tasks in probe-target space;
               ant-goal: trace(A)/d multivariate OLS; MW: band-axis OLS on train tasks)
  below/above  beyond-hull slopes (1-D/circular only)
  band means   seed-mean decoded estimate per OOD band side vs true band mean
  gain_*       requested-direction gain per band: mean(est - edge)/mean(true - edge)
               (1-D/circular per side; ant-goal: sum s_hat / sum s_true along the nearest-
               train excursion, i.e. the paper's q pooled; MW: box-edge frac on the band
               axis, moderate only per protocol) -> 0 = snap at the edge, 1 = recovered.
Writes <out>/e1_long.csv, <out>/e1_summary.json, <out>/e1_summary.md
"""
import argparse, csv, json, os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from hullsnap.dt_common import thetas_from_manifest, load_manifest_splits, set_default_exclude_task_ids  # noqa
from hullsnap.task_metric import nearest_train  # noqa

# HULLSNAP_DATA: root of the readout outputs (analysis/, rebuttal/analysis/, rebuttal/analysis_tf/,
# the layout of the result tree in data/results.tar.xz); HULLSNAP_DATASETS: the converted datasets
RESULTS = os.environ.get('HULLSNAP_DATA', 'results')
PAPER_AN = os.path.join(RESULTS, 'analysis')
REB_AN = os.path.join(RESULTS, 'rebuttal', 'analysis')
REB_TF = os.path.join(RESULTS, 'rebuttal', 'analysis_tf')
DATA = os.environ.get('HULLSNAP_DATASETS', 'data')
FAMILIES = ['cheetah-vel-custom', 'ant-dir-custom', 'ant-goal-custom', 'humanoid-dir-custom',
            'hopper-mass', 'hopper-friction', 'walker-mass', 'walker-friction',
            'mw-reach', 'mw-reach-wall', 'mw-push', 'mw-pick-place', 'mw-plate-slide', 'mw-soccer',
            'cheetah-vel-n10', 'ant-dir-n10']   # E4 task-count variants (own manifests, heldin split)
# Patterns may use {s} (seed), {fam} (family dir) and {base} (family without -custom).
# Arms whose key starts with 'e4_n10' apply only to *-n10 families; all other arms skip them.
ARMS = [
    ('paper_pdt_act', PAPER_AN, 'probe_rollout_pdt_seed{s}_iter100000_few_shot.csv', 'paper: PDT acting, per-task RTG, full episode'),
    ('paper_dpt_act', PAPER_AN, 'probe_rollout_dpt_seed{s}_iter100000_few_shot.csv', 'paper: mini-DPT acting, full episode'),
    ('e1a_pdt_crtg', REB_AN, 'probe_rollout_pdt_seed{s}_crtg_few_shot.csv', 'E2: PDT acting, constant RTG (train mean), full episode'),
    ('e1a_pdt_crtg_t0', REB_AN, 'probe_rollout_pdt_seed{s}_crtg_few_shot_t0-0.csv', 'E1a: PDT first step t=0, constant RTG'),
    ('e1a_pdt_crtg_t04', REB_AN, 'probe_rollout_pdt_seed{s}_crtg_few_shot_t0-4.csv', 'E1a: PDT t in [0,4], constant RTG'),
    ('e1a_dpt_t0', REB_AN, 'probe_rollout_dpt_seed{s}_iter100000_few_shot_t0-0.csv', 'E1a: mini-DPT first step t=0'),
    ('e1a_dpt_t04', REB_AN, 'probe_rollout_dpt_seed{s}_iter100000_few_shot_t0-4.csv', 'E1a: mini-DPT t in [0,4]'),
    ('e1b_pdt', REB_TF, 'probe_rollout_pdt_seed{s}_iter100000_few_shot.csv', 'E1b: PDT teacher-forced (ref task 19), prompt only varies, ref RTG'),
    ('e1b_pdt_t04', REB_TF, 'probe_rollout_pdt_seed{s}_iter100000_few_shot_t0-4.csv', 'E1b: PDT teacher-forced, t in [0,4]'),
    ('e1b_dpt', REB_TF, 'probe_rollout_dpt_seed{s}_iter100000_few_shot.csv', 'E1b: mini-DPT teacher-forced, context only varies'),
    ('e1b_dpt_t04', REB_TF, 'probe_rollout_dpt_seed{s}_iter100000_few_shot_t0-4.csv', 'E1b: mini-DPT teacher-forced, t in [0,4]'),
    ('e1b_pdt_ref37', REB_TF, 'probe_rollout_pdt_seed{s}_iter100000_ref37_few_shot.csv', 'E1b: PDT teacher-forced, OOD reference trajectory (task 37)'),
    ('e1b_dpt_ref37', REB_TF, 'probe_rollout_dpt_seed{s}_iter100000_ref37_few_shot.csv', 'E1b: mini-DPT teacher-forced, OOD reference (task 37)'),
    ('e1b_pdt_rtgtask', REB_TF, 'probe_rollout_pdt_seed{s}_iter100000_rtgtask_few_shot.csv', 'E1b: PDT teacher-forced, per-task RTG (leak check)'),
    ('e1b_pdt_zs', REB_TF, 'probe_rollout_pdt_seed{s}_iter100000_zero_shot.csv', 'E1b control: PDT prompt removed'),
    ('e1b_dpt_zs', REB_TF, 'probe_rollout_dpt_seed{s}_iter100000_zero_shot.csv', 'E1b control: mini-DPT empty context'),
    ('e1a_pdt_zs', REB_AN, 'probe_rollout_pdt_seed{s}_crtg_zero_shot.csv', 'E1a control: PDT acting, prompt removed (RTG token still carries per-step reward)'),
    # ---- E3 scale: PDT-M (6L/256/4h), PDT-L (12L/512/8h), DPT-M (8L/256/4h) ----
    ('e3_pdtM_crtg', REB_AN, 'probe_rollout_pdtM_seed{s}_crtg_few_shot.csv', 'E3: PDT-M acting, constant RTG, full episode'),
    ('e3_pdtM_crtg_t0', REB_AN, 'probe_rollout_pdtM_seed{s}_crtg_few_shot_t0-0.csv', 'E3: PDT-M first step t=0'),
    ('e3_pdtM_crtg_t04', REB_AN, 'probe_rollout_pdtM_seed{s}_crtg_few_shot_t0-4.csv', 'E3: PDT-M t in [0,4]'),
    ('e3_pdtM_zs', REB_AN, 'probe_rollout_pdtM_seed{s}_crtg_zero_shot.csv', 'E3 control: PDT-M acting, prompt removed'),
    ('e3_pdtM_tf', REB_TF, 'probe_rollout_{fam}_pdtM_seed{s}_few_shot.csv', 'E3: PDT-M teacher-forced (ref task 19), prompt only varies'),
    ('e3_pdtM_tf_t04', REB_TF, 'probe_rollout_{fam}_pdtM_seed{s}_few_shot_t0-4.csv', 'E3: PDT-M teacher-forced, t in [0,4]'),
    ('e3_pdtM_tf_zs', REB_TF, 'probe_rollout_{fam}_pdtM_seed{s}_zero_shot.csv', 'E3 control: PDT-M teacher-forced, prompt removed'),
    ('e3_pdtL_crtg', REB_AN, 'probe_rollout_pdtL_seed{s}_crtg_few_shot.csv', 'E3: PDT-L acting, constant RTG, full episode'),
    ('e3_pdtL_crtg_t0', REB_AN, 'probe_rollout_pdtL_seed{s}_crtg_few_shot_t0-0.csv', 'E3: PDT-L first step t=0'),
    ('e3_pdtL_crtg_t04', REB_AN, 'probe_rollout_pdtL_seed{s}_crtg_few_shot_t0-4.csv', 'E3: PDT-L t in [0,4]'),
    ('e3_pdtL_zs', REB_AN, 'probe_rollout_pdtL_seed{s}_crtg_zero_shot.csv', 'E3 control: PDT-L acting, prompt removed'),
    ('e3_pdtL_tf', REB_TF, 'probe_rollout_{fam}_pdtL_seed{s}_few_shot.csv', 'E3: PDT-L teacher-forced, prompt only varies'),
    ('e3_pdtL_tf_t04', REB_TF, 'probe_rollout_{fam}_pdtL_seed{s}_few_shot_t0-4.csv', 'E3: PDT-L teacher-forced, t in [0,4]'),
    ('e3_pdtL_tf_zs', REB_TF, 'probe_rollout_{fam}_pdtL_seed{s}_zero_shot.csv', 'E3 control: PDT-L teacher-forced, prompt removed'),
    ('e3_dptM', REB_AN, 'probe_rollout_dptM_seed{s}_few_shot.csv', 'E3: DPT-M acting, full episode'),
    ('e3_dptM_t0', REB_AN, 'probe_rollout_dptM_seed{s}_few_shot_t0-0.csv', 'E3: DPT-M first step t=0'),
    ('e3_dptM_t04', REB_AN, 'probe_rollout_dptM_seed{s}_few_shot_t0-4.csv', 'E3: DPT-M t in [0,4]'),
    ('e3_dptM_tf', REB_TF, 'probe_rollout_{fam}_dptM_seed{s}_few_shot.csv', 'E3: DPT-M teacher-forced, context only varies'),
    ('e3_dptM_tf_t04', REB_TF, 'probe_rollout_{fam}_dptM_seed{s}_few_shot_t0-4.csv', 'E3: DPT-M teacher-forced, t in [0,4]'),
    ('e3_dptM_tf_zs', REB_TF, 'probe_rollout_{fam}_dptM_seed{s}_zero_shot.csv', 'E3 control: DPT-M teacher-forced, empty context'),
    # ---- E4 task count: N39 (39 train tasks, same hull; instruments run under the base family) ----
    ('e4_n39_pdt_crtg', REB_AN, 'probe_rollout_{base}-n39_pdt_seed{s}_crtg_few_shot.csv', 'E4: PDT N39 acting, constant RTG, full episode'),
    ('e4_n39_pdt_crtg_t0', REB_AN, 'probe_rollout_{base}-n39_pdt_seed{s}_crtg_few_shot_t0-0.csv', 'E4: PDT N39 first step t=0'),
    ('e4_n39_pdt_crtg_t04', REB_AN, 'probe_rollout_{base}-n39_pdt_seed{s}_crtg_few_shot_t0-4.csv', 'E4: PDT N39 t in [0,4]'),
    ('e4_n39_pdt_zs', REB_AN, 'probe_rollout_{base}-n39_pdt_seed{s}_crtg_zero_shot.csv', 'E4 control: PDT N39 acting, prompt removed'),
    ('e4_n39_pdt_tf', REB_TF, 'probe_rollout_{base}-n39_pdt_seed{s}_few_shot.csv', 'E4: PDT N39 teacher-forced, prompt only varies'),
    ('e4_n39_pdt_tf_t04', REB_TF, 'probe_rollout_{base}-n39_pdt_seed{s}_few_shot_t0-4.csv', 'E4: PDT N39 teacher-forced, t in [0,4]'),
    ('e4_n39_pdt_tf_zs', REB_TF, 'probe_rollout_{base}-n39_pdt_seed{s}_zero_shot.csv', 'E4 control: PDT N39 teacher-forced, prompt removed'),
    # ---- E4 task count: N10 (10 train tasks, same hull, 10 held-in interpolation tasks; own family dir) ----
    ('e4_n10_pdt_crtg', REB_AN, 'probe_rollout_pdt_seed{s}_crtg_few_shot.csv', 'E4: PDT N10 acting, constant RTG, full episode'),
    ('e4_n10_pdt_crtg_t0', REB_AN, 'probe_rollout_pdt_seed{s}_crtg_few_shot_t0-0.csv', 'E4: PDT N10 first step t=0'),
    ('e4_n10_pdt_crtg_t04', REB_AN, 'probe_rollout_pdt_seed{s}_crtg_few_shot_t0-4.csv', 'E4: PDT N10 t in [0,4]'),
    ('e4_n10_pdt_zs', REB_AN, 'probe_rollout_pdt_seed{s}_crtg_zero_shot.csv', 'E4 control: PDT N10 acting, prompt removed'),
    ('e4_n10_pdt_tf', REB_TF, 'probe_rollout_{fam}_pdt_seed{s}_few_shot.csv', 'E4: PDT N10 teacher-forced, prompt only varies'),
    ('e4_n10_pdt_tf_t04', REB_TF, 'probe_rollout_{fam}_pdt_seed{s}_few_shot_t0-4.csv', 'E4: PDT N10 teacher-forced, t in [0,4]'),
    ('e4_n10_pdt_tf_zs', REB_TF, 'probe_rollout_{fam}_pdt_seed{s}_zero_shot.csv', 'E4 control: PDT N10 teacher-forced, prompt removed'),
    ('e4_n10_dpt', REB_AN, 'probe_rollout_dpt_seed{s}_few_shot.csv', 'E4: mini-DPT N10 acting, full episode'),
    ('e4_n10_dpt_t0', REB_AN, 'probe_rollout_dpt_seed{s}_few_shot_t0-0.csv', 'E4: mini-DPT N10 first step t=0'),
    ('e4_n10_dpt_t04', REB_AN, 'probe_rollout_dpt_seed{s}_few_shot_t0-4.csv', 'E4: mini-DPT N10 t in [0,4]'),
    ('e4_n10_dpt_tf', REB_TF, 'probe_rollout_{fam}_dpt_seed{s}_few_shot.csv', 'E4: mini-DPT N10 teacher-forced, context only varies'),
    ('e4_n10_dpt_tf_t04', REB_TF, 'probe_rollout_{fam}_dpt_seed{s}_few_shot_t0-4.csv', 'E4: mini-DPT N10 teacher-forced, t in [0,4]'),
    ('e4_n10_dpt_tf_zs', REB_TF, 'probe_rollout_{fam}_dpt_seed{s}_zero_shot.csv', 'E4 control: mini-DPT N10 teacher-forced, empty context'),
]
AXIS_DIM = {'x': 0, 'y': 1, 'z': 2}


def wrap_pi(a):
    return (np.asarray(a, dtype=float) + np.pi) % (2 * np.pi) - np.pi


def ols(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    if len(x) < 2 or np.var(x) < 1e-6 * max(np.mean(x) ** 2, 1e-12):
        return float('nan')
    return float(np.cov(x, y, bias=True)[0, 1] / np.var(x))


def msd(v):
    a = np.asarray([x for x in v if x is not None], float)
    a = a[np.isfinite(a)]
    if len(a) == 0:
        return (float('nan'), float('nan'), 0)
    return (float(a.mean()), float(a.std()), int(len(a)))


class Geom:
    def __init__(self, fam, manifest):
        self.fam = fam
        hull = manifest['hull']
        self.raw = thetas_from_manifest(manifest)
        self.splits = load_manifest_splits(manifest)
        self.split_of = {t: s for s, ids in self.splits.items() for t in ids}
        self.train_ids = list(self.splits['train'])
        if hull.get('type') == 'interval' and hull.get('circular'):
            self.kind = 'circular'
            lo, hi = [float(v) for v in hull['bounds']]
            self.center = 0.5 * (lo + hi)
            self.hull_u = (lo - self.center, hi - self.center)
            self.u_true = {t: float(wrap_pi(self.raw[t, 0] - self.center)) for t in range(len(self.raw))}
        elif hull.get('type') == 'interval':
            self.kind = '1d'
            if 'log_bounds' in hull:
                self.hull_u = tuple(float(v) for v in hull['log_bounds'])
                base = float(hull.get('log_base', 1.5))
                self.u_true = {t: float(np.log(self.raw[t, 0]) / np.log(base)) for t in range(len(self.raw))}
            else:
                self.hull_u = tuple(float(v) for v in hull['bounds'])
                self.u_true = {t: float(self.raw[t, 0]) for t in range(len(self.raw))}
        elif hull.get('type') == 'box':
            self.kind = 'mw'
            d = AXIS_DIM[manifest['band_axis']]
            bb = manifest['band_boundaries']
            t_lo, t_hi = float(bb['train'][0][d]), float(bb['train'][1][d])
            m_lo, m_hi = float(bb['moderate'][0][d]), float(bb['moderate'][1][d])
            self.axis = d
            if m_lo >= t_hi:
                self.edge, self.dir = t_hi, +1.0
            else:
                self.edge, self.dir = t_lo, -1.0
        else:
            self.kind = 'antgoal'
            self.train_thetas = {int(t): self.raw[int(t)] for t in self.train_ids}

    def side_of(self, u):
        lo, hi = self.hull_u
        if u < lo - 1e-9:
            return 'below'
        if u > hi + 1e-9:
            return 'above'
        return 'inside'

    # ---- per-seed metrics from {tid: theta_hat vector} ----------------------
    def metrics(self, hat):
        # tasks outside every manifest split are ignored; a no-op unless a task
        # id was excluded (E5, --exclude_task_ids) since all 40 ids
        # belong to a split by default
        hat = {t: v for t, v in hat.items() if t in self.split_of}
        out = {}
        if self.kind in ('1d', 'circular'):
            if self.kind == 'circular':
                ang = {t: float(np.arctan2(v[1], v[0])) for t, v in hat.items()}
                u_hat = {t: self.u_true[t] + float(wrap_pi(wrap_pi(a - self.center) - self.u_true[t]))
                         for t, a in ang.items()}
            else:
                u_hat = {t: float(v[0]) for t, v in hat.items()}
            lo, hi = self.hull_u
            for region in ('inside', 'below', 'above'):
                ids = [t for t in u_hat if self.side_of(self.u_true[t]) == region]
                out[f'slope_{region}'] = ols([self.u_true[t] for t in ids], [u_hat[t] for t in ids])
            if 'heldin' in self.splits:   # N10: in-hull slope on train ids vs held-in (interpolation) ids
                for sp in ('train', 'heldin'):
                    ids = [t for t in u_hat if self.split_of.get(t) == sp]
                    out[f'slope_{sp}'] = ols([self.u_true[t] for t in ids], [u_hat[t] for t in ids])
            for sp in ('moderate', 'extreme'):
                for side, edge, dr in (('below', lo, -1.0), ('above', hi, +1.0)):
                    ids = [t for t in u_hat if self.split_of.get(t) == sp and self.side_of(self.u_true[t]) == side]
                    if not ids:
                        continue
                    eh = np.mean([u_hat[t] for t in ids]); et = np.mean([self.u_true[t] for t in ids])
                    out[f'mean_{sp}_{side}'] = float(eh)
                    out[f'true_{sp}_{side}'] = float(et)
                    den = (et - edge) * dr
                    out[f'gain_{sp}_{side}'] = float((eh - edge) * dr / den) if abs(den) > 1e-9 else float('nan')
            # pooled beyond-hull gain (both sides, both bands)
            num = den = 0.0
            for t in u_hat:
                s = self.side_of(self.u_true[t])
                if s == 'inside':
                    continue
                edge, dr = (lo, -1.0) if s == 'below' else (hi, +1.0)
                num += (u_hat[t] - edge) * dr; den += (self.u_true[t] - edge) * dr
            out['gain_beyond'] = float(num / den) if den > 1e-9 else float('nan')
        elif self.kind == 'antgoal':
            ids = [t for t in hat if t in self.train_thetas]
            X = np.stack([self.raw[t] for t in ids]); Y = np.stack([hat[t] for t in ids])
            A, *_ = np.linalg.lstsq(X - X.mean(0), Y - Y.mean(0), rcond=None)
            out['slope_inside'] = float(np.trace(A) / A.shape[0])
            for sp in ('moderate', 'extreme', 'beyond'):
                num = den = 0.0; qs = []
                for t in hat:
                    s = self.split_of.get(t)
                    if s == 'train' or (sp != 'beyond' and s != sp):
                        continue
                    nn, _ = nearest_train(self.fam, self.raw[t], self.train_thetas)
                    p = self.raw[nn]; v = self.raw[t] - p; n = float(np.linalg.norm(v))
                    if n < 1e-9:
                        continue
                    sh = float((v / n) @ (hat[t] - p)); num += sh; den += n; qs.append(sh / n)
                if den > 0:
                    out[f'gain_{sp}'] = float(num / den)
                    if sp != 'beyond':
                        out[f'q_{sp}'] = float(np.mean(qs))
        else:  # mw
            d, edge, dr = self.axis, self.edge, self.dir
            ids = [t for t in hat if self.split_of.get(t) == 'train']
            out['slope_inside'] = ols([self.raw[t, d] for t in ids], [hat[t][d] for t in ids])
            for sp in ('moderate', 'extreme'):
                ids = [t for t in hat if self.split_of.get(t) == sp]
                if not ids:
                    continue
                disp = np.array([(hat[t][d] - edge) * dr for t in ids])
                tdisp = np.array([(self.raw[t, d] - edge) * dr for t in ids])
                out[f'gain_{sp}'] = float(disp.mean() / tdisp.mean()) if abs(tdisp.mean()) > 1e-9 else float('nan')
                out[f'cross_{sp}'] = float((disp > 0).mean())
                out[f'disp_{sp}'] = float(disp.mean()); out[f'truedisp_{sp}'] = float(tdisp.mean())
            out['gain_beyond'] = out.get('gain_moderate', float('nan'))
        return out


def read_probe(path):
    rows = list(csv.DictReader(open(path, newline='')))
    if not rows:
        return None
    d = sum(1 for k in rows[0] if k.startswith('theta_hat_mean_'))
    layer = [r for r in rows if r['row_type'] == 'layer_cv']
    sel = [r for r in layer if r['selected'] in ('1', 'True', 'true')]
    head = sel[0] if sel else max(layer, key=lambda r: float(r['cv_r2']))
    l0 = [r for r in layer if r['layer'] == '0'][0]
    est = {'headline': {}, 'layer0': {}}
    for r in rows:
        if r['row_type'] != 'task':
            continue
        est['layer0' if r['role'].startswith('layer0') else 'headline'][int(r['task_id'])] = np.array([float(r[f'theta_hat_mean_{j}']) for j in range(d)])
    return {'cv_r2': float(head['cv_r2']), 'layer': int(head['layer']), 'l0_r2': float(l0['cv_r2']),
            'r2_moderate': float(head['r2_moderate']) if head['r2_moderate'] else float('nan'),
            'r2_extreme': float(head['r2_extreme']) if head['r2_extreme'] else float('nan'),
            'r2_heldin': float(head['r2_heldin']) if head.get('r2_heldin') else float('nan')}, est


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.join(RESULTS, 'rebuttal', 'agg'))
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2, 3, 4, 5])
    ap.add_argument('--families', nargs='+', default=FAMILIES)
    ap.add_argument('--out_subdir', default=None,
                    help='write into <out>/<out_subdir> instead of <out> (e.g. e5)')
    ap.add_argument('--exclude_task_ids', type=str, nargs='*', default=None,
                    help="family-scoped task ids dropped before aggregation, e.g. "
                         "'ant-goal-custom:30' (E5, the duplicate of id 29). "
                         "A bare id applies to EVERY family. Default: none, identical "
                         "to the earlier behavior.")
    a = ap.parse_args()
    if a.out_subdir:
        a.out = os.path.join(a.out, a.out_subdir)
    if a.exclude_task_ids:
        set_default_exclude_task_ids(a.exclude_task_ids)   # Geom() picks it up via load_manifest_splits
    os.makedirs(a.out, exist_ok=True)
    long_rows, summary, md = [], {}, []
    for fam in a.families:
        man = json.load(open(os.path.join(DATA, fam, 'manifest.json')))
        g = Geom(fam, man)
        summary[fam] = {'kind': g.kind, 'arms': {}}
        per_arm = {}
        is_n10 = fam.endswith('-n10')
        base = fam[:-len('-custom')] if fam.endswith('-custom') else fam
        for key, root, pat, desc in ARMS:
            if key.startswith('e4_n10') != is_n10:
                continue
            per_seed = {}
            for s in a.seeds:
                p = os.path.join(root, fam, pat.format(s=s, fam=fam, base=base))
                if not os.path.exists(p):
                    continue
                r = read_probe(p)
                if r is None:   # header-only CSV left by a crashed probe run; skip
                    print(f'[skip truncated] {p}', file=sys.stderr); continue
                meta, est = r
                m = dict(meta)
                for k, v in g.metrics(est['headline']).items():
                    m[k] = v
                for k, v in g.metrics(est['layer0']).items():
                    m['l0_' + k] = v
                per_seed[s] = m
                for k, v in m.items():
                    long_rows.append({'family': fam, 'arm': key, 'seed': s, 'metric': k, 'value': v})
            if not per_seed:
                continue
            keys = sorted({k for m in per_seed.values() for k in m})
            agg = {k: msd([m.get(k) for m in per_seed.values()]) for k in keys}
            agg['n_seeds'] = len(per_seed)
            agg['seeds'] = sorted(per_seed)
            agg['desc'] = desc
            per_arm[key] = agg
            summary[fam]['arms'][key] = {k: (list(v) if isinstance(v, tuple) else v) for k, v in agg.items()}
        # ---- markdown --------------------------------------------------------
        def f(agg, k, pm=True):
            if k not in agg:
                return ''
            m, sd, n = agg[k]
            if n == 0:
                return ''
            return f'{m:+.3f} \u00b1 {sd:.3f}' if pm else f'{m:+.3f}'
        md.append(f'\n## {fam}  ({g.kind})\n')
        if g.kind in ('1d', 'circular'):
            lo, hi = g.hull_u
            md.append(f'hull (probe space) [{lo:.3f}, {hi:.3f}]. Band means: decoded (true).\n')
            md.append('| arm | n | CV R\u00b2 | L0 R\u00b2 | in | below | above | mod\u2193 | mod\u2191 | ext\u2193 | ext\u2191 | gain\u2193mod | gain\u2191mod | gain\u2193ext | gain\u2191ext | gain_beyond | L0 gain_beyond |' + (' R\u00b2 heldin | slope train | slope heldin |' if 'heldin' in g.splits else ''))
            md.append('|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|' + ('---|---|---|' if 'heldin' in g.splits else ''))
            for key, agg in per_arm.items():
                def bm(sp, side):
                    k = f'mean_{sp}_{side}'
                    if k not in agg or agg[k][2] == 0:
                        return ''
                    return f'{agg[k][0]:.2f}\u00b1{agg[k][1]:.2f} ({agg[f"true_{sp}_{side}"][0]:.2f})'
                md.append(f"| {key} | {agg['n_seeds']} | {f(agg,'cv_r2')} | {f(agg,'l0_r2')} | {f(agg,'slope_inside')} | "
                          f"{f(agg,'slope_below')} | {f(agg,'slope_above')} | {bm('moderate','below')} | {bm('moderate','above')} | "
                          f"{bm('extreme','below')} | {bm('extreme','above')} | {f(agg,'gain_moderate_below')} | {f(agg,'gain_moderate_above')} | "
                          f"{f(agg,'gain_extreme_below')} | {f(agg,'gain_extreme_above')} | {f(agg,'gain_beyond')} | {f(agg,'l0_gain_beyond')} |"
                          + (f" {f(agg,'r2_heldin')} | {f(agg,'slope_train')} | {f(agg,'slope_heldin')} |" if 'heldin' in g.splits else ''))
        elif g.kind == 'antgoal':
            md.append('| arm | n | CV R\u00b2 | L0 R\u00b2 | in (tr A/d) | q mod | q ext | gain mod | gain ext | gain_beyond | L0 gain_beyond |')
            md.append('|---|---|---|---|---|---|---|---|---|---|---|')
            for key, agg in per_arm.items():
                md.append(f"| {key} | {agg['n_seeds']} | {f(agg,'cv_r2')} | {f(agg,'l0_r2')} | {f(agg,'slope_inside')} | {f(agg,'q_moderate')} | "
                          f"{f(agg,'q_extreme')} | {f(agg,'gain_moderate')} | {f(agg,'gain_extreme')} | {f(agg,'gain_beyond')} | {f(agg,'l0_gain_beyond')} |")
        else:
            md.append(f'band axis {man["band_axis"]}, train edge {g.edge:g}, outward dir {g.dir:+g}. MW protocol: moderate only (extreme shown for information).\n')
            md.append('| arm | n | CV R\u00b2 | L0 R\u00b2 | in-axis slope | disp mod [m] (true) | frac mod | cross mod | frac ext (info) | L0 frac mod |')
            md.append('|---|---|---|---|---|---|---|---|---|---|')
            for key, agg in per_arm.items():
                dm = f"{agg['disp_moderate'][0]:+.4f}\u00b1{agg['disp_moderate'][1]:.4f} ({agg['truedisp_moderate'][0]:+.4f})" if 'disp_moderate' in agg else ''
                md.append(f"| {key} | {agg['n_seeds']} | {f(agg,'cv_r2')} | {f(agg,'l0_r2')} | {f(agg,'slope_inside')} | {dm} | {f(agg,'gain_moderate')} | "
                          f"{f(agg,'cross_moderate')} | {f(agg,'gain_extreme')} | {f(agg,'l0_gain_moderate')} |")
    with open(os.path.join(a.out, 'e1_long.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=['family', 'arm', 'seed', 'metric', 'value']); w.writeheader(); w.writerows(long_rows)
    json.dump(summary, open(os.path.join(a.out, 'e1_summary.json'), 'w'), indent=1)
    hdr = ['# E1/E2 fixed-state readout aggregation', '', __doc__, '', 'Arms:'] + [f'- `{k}`: {d}' for k, _, _, d in ARMS]
    if a.exclude_task_ids:
        hdr.insert(1, f'**E5 variant**: exclusion spec `{" ".join(a.exclude_task_ids)}` applied to every split '
                      f'(ant-goal-custom:30 drops the id-29 duplicate; the ant-goal extreme band is then 9 tasks on the 90-123 deg arc).')
    open(os.path.join(a.out, 'e1_summary.md'), 'w').write('\n'.join(hdr + md) + '\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main()

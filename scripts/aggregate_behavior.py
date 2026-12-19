#!/usr/bin/env python
"""E3/E4 behavioral + action-inversion aggregation for HalfCheetah-Vel.

Reads the per-task inversion CSVs written by invert_actions.py (few_shot mode) and applies
the same 1-D hull geometry as aggregate_probes.py to three readouts:
  behavior  = achieved_vel_steady_mean   (what the agent actually does, t >= 100)
  behav_all = achieved_vel_mean          (full episode)
  inversion = theta_hat_soft_mean_0      (action inversion against the 40 SAC experts)
Also reports mean return and inversion top-1 hit rate per split.
Output: <out>/behavior_summary.{md,json}, behavior_long.csv
"""
import argparse, csv, json, os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'scripts')); sys.path.insert(0, ROOT)
from aggregate_probes import Geom, msd, PAPER_AN, REB_AN, DATA  # noqa

ARMS = [
    ('paper_pdt', PAPER_AN, 'inversion_pdt_seed{s}_iter100000.csv', 'paper: Prompt-DT S (3L/128), per-task RTG'),
    ('paper_dpt', PAPER_AN, 'inversion_dpt_seed{s}_iter100000.csv', 'paper: mini-DPT S (4L/128)'),
    ('e2_pdt_crtg', REB_AN, 'inversion_pdt_seed{s}_crtg.csv', 'E2: Prompt-DT S, constant RTG'),
    ('e3_pdtM_crtg', REB_AN, 'inversion_pdtM_seed{s}_crtg.csv', 'E3: Prompt-DT M (6L/256/4h), constant RTG'),
    ('e3_pdtL_crtg', REB_AN, 'inversion_pdtL_seed{s}_crtg.csv', 'E3: Prompt-DT L (12L/512/8h), constant RTG'),
    ('e3_dptM', REB_AN, 'inversion_dptM_seed{s}.csv', 'E3: mini-DPT M (8L/256/4h)'),
    ('e4_n39_pdt_crtg', REB_AN, 'inversion_{base}-n39_pdt_seed{s}_crtg.csv', 'E4: Prompt-DT S, 39 train tasks, constant RTG'),
    ('e4_n10_pdt_crtg', REB_AN, 'inversion_pdt_seed{s}_crtg.csv', 'E4: Prompt-DT S, 10 train tasks (+10 held-in), constant RTG'),
    ('e4_n10_dpt', REB_AN, 'inversion_dpt_seed{s}.csv', 'E4: mini-DPT S, 10 train tasks (+10 held-in)'),
]
READOUTS = {'behavior': 'achieved_vel_steady_mean', 'behav_all': 'achieved_vel_mean',
            'inversion': 'theta_hat_soft_mean_0'}
# circular families (ant-dir): heading readouts; Geom.metrics expects (cos, sin) vectors
READOUTS_CIRC = {'behavior': 'achieved_heading_steady', 'behav_all': 'achieved_heading',
                 'inversion': 'theta_hat_soft_mean_0'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.join(os.environ.get('HULLSNAP_DATA', 'results'), 'rebuttal', 'agg'))
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2, 3, 4, 5])
    ap.add_argument('--families', nargs='+', default=['cheetah-vel-custom', 'cheetah-vel-n10', 'ant-dir-custom', 'ant-dir-n10'])
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    long_rows, summary, md = [], {}, []
    for fam in a.families:
        man = json.load(open(os.path.join(DATA, fam, 'manifest.json')))
        g = Geom(fam, man)
        is_n10 = fam.endswith('-n10')
        base = fam[:-len('-custom')] if fam.endswith('-custom') else fam
        summary[fam] = {}
        md.append(f'\n## {fam}  hull [{g.hull_u[0]:.2f}, {g.hull_u[1]:.2f}] ({g.kind}; few_shot; band means decoded (true); circular = radians in the sector-centred frame)\n')
        md.append('| arm | readout | n | in | below | above | mod\u2193 | mod\u2191 | ext\u2193 | ext\u2191 | gain_beyond | ret train | ret mod | ret ext | top1 train |' + (' ret heldin | slope heldin |' if is_n10 else ''))
        md.append('|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|' + ('---|---|' if is_n10 else ''))
        for key, root, pat, desc in ARMS:
            if key.startswith('e4_n10') != is_n10:
                continue
            per_seed = {}
            for s in a.seeds:
                p = os.path.join(root, fam, pat.format(s=s, base=base))
                if not os.path.exists(p):
                    continue
                rows = [r for r in csv.DictReader(open(p, newline='')) if r['mode'] == 'few_shot']
                if not rows:
                    continue
                m = {}
                rds = READOUTS_CIRC if g.kind == 'circular' else READOUTS
                for rd, col in rds.items():
                    if g.kind == 'circular':
                        hat = {int(r['task_id']): np.array([np.cos(float(r[col])), np.sin(float(r[col]))]) for r in rows if r.get(col, '') != ''}
                    else:
                        hat = {int(r['task_id']): np.array([float(r[col])]) for r in rows if r.get(col, '') != ''}
                    if not hat:
                        continue
                    for k, v in g.metrics(hat).items():
                        m[f'{rd}:{k}'] = v
                for sp in ('train', 'heldin', 'moderate', 'extreme'):
                    rr = [r for r in rows if r['split'] == sp]
                    if rr:
                        m[f'ret_{sp}'] = float(np.mean([float(r['return_mean']) for r in rr]))
                        m[f'top1_{sp}'] = float(np.mean([float(r['top1_hit_rate']) for r in rr]))
                per_seed[s] = m
                for k, v in m.items():
                    long_rows.append({'family': fam, 'arm': key, 'seed': s, 'metric': k, 'value': v})
            if not per_seed:
                continue
            keys = sorted({k for mm in per_seed.values() for k in mm})
            agg = {k: msd([mm.get(k) for mm in per_seed.values()]) for k in keys}
            agg['n_seeds'] = len(per_seed); agg['seeds'] = sorted(per_seed); agg['desc'] = desc
            summary[fam][key] = {k: (list(v) if isinstance(v, tuple) else v) for k, v in agg.items()}

            def f(k, fmt='{:+.3f}'):
                if k not in agg or agg[k][2] == 0:
                    return ''
                return (fmt + ' \u00b1 {:.3f}').format(agg[k][0], agg[k][1])

            def bm(rd, sp, side):
                k = f'{rd}:mean_{sp}_{side}'
                if k not in agg or agg[k][2] == 0:
                    return ''
                return f'{agg[k][0]:.2f}\u00b1{agg[k][1]:.2f} ({agg[f"{rd}:true_{sp}_{side}"][0]:.2f})'
            for rd in ('behavior', 'inversion'):
                if f'{rd}:slope_inside' not in agg:
                    continue
                md.append(f"| {key} | {rd} | {agg['n_seeds']} | {f(rd+':slope_inside')} | {f(rd+':slope_below')} | {f(rd+':slope_above')} | "
                          f"{bm(rd,'moderate','below')} | {bm(rd,'moderate','above')} | {bm(rd,'extreme','below')} | {bm(rd,'extreme','above')} | "
                          f"{f(rd+':gain_beyond')} | {f('ret_train','{:.0f}')} | {f('ret_moderate','{:.0f}')} | {f('ret_extreme','{:.0f}')} | {f('top1_train','{:.2f}')} |"
                          + (f" {f('ret_heldin','{:.0f}')} | {f(rd+':slope_heldin')} |" if is_n10 else ''))
    with open(os.path.join(a.out, 'behavior_long.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=['family', 'arm', 'seed', 'metric', 'value']); w.writeheader(); w.writerows(long_rows)
    json.dump(summary, open(os.path.join(a.out, 'behavior_summary.json'), 'w'), indent=1)
    hdr = ['# Behavioral / inversion aggregation (HalfCheetah-Vel)', '', __doc__, 'Arms:'] + [f'- `{k}`: {d}' for k, _, _, d in ARMS]
    open(os.path.join(a.out, 'behavior_summary.md'), 'w').write('\n'.join(hdr + md) + '\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main()

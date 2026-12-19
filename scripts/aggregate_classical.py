#!/usr/bin/env python
"""E6: classical context encoders (CSRO / UNICORN / ER-TRL) on 8 MuJoCo
families with every available seed. Same definitions as aggregate_d3_classical.py:
  in_hull slope  = trace(A)/d of the multivariate OLS theta_hat ~ A theta + b on TRAIN tasks
  gain(region)   = sum(s_hat)/sum(s_true) along each OOD task's nearest-train excursion
                   (0 = nothing recovered beyond the nearest training task, 1 = full)
  slope(region)  = OLS of s_hat on s_true (NaN when s_true is degenerate, e.g. ant-goal moderate)
  probe R^2      = ridge z->theta LOO-CV on train tasks (from *_meta.json), gate 0.70
Writes <out>/e6_summary.{md,json,csv}
"""
import argparse, csv, glob, json, os, re, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hullsnap.dt_common import resolve_exclude_task_ids  # noqa: E402
ROOT = os.path.join(os.environ.get('HULLSNAP_DATA', 'results'), 'rebuttal', 'analysis_classical')
ALGOS = ['csro', 'unicorn', 'ertrl']
LABEL = {'csro': 'CSRO', 'unicorn': 'UNICORN', 'ertrl': 'ER-TRL'}


def load_run(stem):
    rows = list(csv.DictReader(open(stem + '.csv')))
    meta = json.load(open(stem + '_meta.json'))
    d = sum(1 for k in rows[0] if k.startswith('theta_hat_mean_'))
    by = {}
    for r in rows:
        by[int(r['task_id'])] = dict(split=r['split'], nearest=int(r['nearest_train']),
                                     theta=np.array([float(r[f'theta_{j}']) for j in range(d)]),
                                     hat=np.array([float(r[f'theta_hat_mean_{j}']) for j in range(d)]),
                                     ret=float(r['return_mean']))
    return by, meta


def ols(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 2 or np.var(x) < 1e-6 * np.mean(x) ** 2:
        return float('nan')
    return float(np.cov(x, y, bias=True)[0, 1] / np.var(x))


def metrics(by):
    out = {}
    ids = [i for i, r in by.items() if r['split'] == 'train']
    X = np.stack([by[i]['theta'] for i in ids]); Y = np.stack([by[i]['hat'] for i in ids])
    A, *_ = np.linalg.lstsq(X - X.mean(0), Y - Y.mean(0), rcond=None)
    out['in_slope'] = float(np.trace(A) / A.shape[0])
    for reg in ('moderate', 'extreme', 'beyond'):
        st, sh = [], []
        for i, r in by.items():
            if r['split'] == 'train' or (reg != 'beyond' and r['split'] != reg):
                continue
            p = by[r['nearest']]['theta']; v = r['theta'] - p; n = float(np.linalg.norm(v))
            if n < 1e-12:
                continue
            st.append(n); sh.append(float((v / n) @ (r['hat'] - p)))
        if st:
            out[f'gain_{reg}'] = float(np.sum(sh) / np.sum(st))
            out[f'slope_{reg}'] = ols(st, sh)
    for sp in ('train', 'moderate', 'extreme'):
        out[f'ret_{sp}'] = float(np.mean([r['ret'] for r in by.values() if r['split'] == sp]))
    return out


def msd(v):
    a = np.asarray(v, float); a = a[np.isfinite(a)]
    return (float(a.mean()), float(a.std()), int(len(a))) if len(a) else (float('nan'), float('nan'), 0)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--root', default=ROOT)
    ap.add_argument('--out', default=os.path.join(os.environ.get('HULLSNAP_DATA', 'results'), 'rebuttal', 'agg'))
    ap.add_argument('--out_subdir', default=None, help='write into <out>/<out_subdir> (e.g. e5)')
    ap.add_argument('--families', nargs='+', default=None, help='restrict to these family dirs')
    ap.add_argument('--exclude_task_ids', type=str, nargs='*', default=None,
                    help="family-scoped task ids dropped before metrics, e.g. 'ant-goal-custom:30' "
                         "(E5). A bare id applies to EVERY family. Default: none.")
    a = ap.parse_args()
    if a.out_subdir:
        a.out = os.path.join(a.out, a.out_subdir)
    exclude = a.exclude_task_ids or []
    fams = sorted(d for d in os.listdir(a.root) if os.path.isdir(os.path.join(a.root, d)) and d != 'logs')
    if a.families:
        fams = [f for f in fams if f in a.families]
    md = ['# E6: classical encoders, 8 families, available seeds', '', __doc__, '',
          '| family | algo | n | probe R\u00b2 (LOO) | in-hull slope | gain mod | gain ext | gain beyond | slope beyond | return ID / mod / ext |',
          '|---|---|---|---|---|---|---|---|---|---|']
    if exclude:
        md.insert(1, f'**E5 variant**: exclusion spec `{" ".join(exclude)}` '
                     f'(ant-goal-custom:30 drops the id-29 duplicate; ant-goal extreme band = 9 tasks on the 90-123 deg arc).')
    summ, longrows = {}, []
    for fam in fams:
        summ[fam] = {}
        for algo in ALGOS:
            stems = sorted(set(re.sub(r'(_meta\.json|\.csv|_z\.npz)$', '', p)
                               for p in glob.glob(os.path.join(a.root, fam, f'classical_{algo}_seed*.csv'))))
            per = {}
            for st in stems:
                s = int(re.search(r'seed(\d+)$', st).group(1))
                by, meta = load_run(st)
                for t in resolve_exclude_task_ids(exclude, family=fam):   # E5 opt-in
                    by.pop(t, None)
                m = metrics(by); m['probe_r2'] = float(meta['probe']['r2_train_loo_cv']); per[s] = m
                for k, v in m.items():
                    longrows.append({'family': fam, 'algo': algo, 'seed': s, 'metric': k, 'value': v})
            if not per:
                continue
            keys = sorted({k for m in per.values() for k in m})
            agg = {k: msd([m.get(k, np.nan) for m in per.values()]) for k in keys}
            agg['seeds'] = sorted(per); summ[fam][algo] = {k: (list(v) if isinstance(v, tuple) else v) for k, v in agg.items()}
            f = lambda k: f'{agg[k][0]:+.3f} \u00b1 {agg[k][1]:.3f}' if k in agg and agg[k][2] else ''
            md.append(f"| {fam} | {LABEL[algo]} | {len(per)} | {f('probe_r2')} | {f('in_slope')} | {f('gain_moderate')} | {f('gain_extreme')} | "
                      f"{f('gain_beyond')} | {f('slope_beyond')} | {agg['ret_train'][0]:.1f} / {agg['ret_moderate'][0]:.1f} / {agg['ret_extreme'][0]:.1f} |")
    os.makedirs(a.out, exist_ok=True)
    open(os.path.join(a.out, 'e6_summary.md'), 'w').write('\n'.join(md) + '\n')
    json.dump(summ, open(os.path.join(a.out, 'e6_summary.json'), 'w'), indent=1)
    with open(os.path.join(a.out, 'e6_long.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=['family', 'algo', 'seed', 'metric', 'value']); w.writeheader(); w.writerows(longrows)
    print('\n'.join(md[4:]))


if __name__ == '__main__':
    main()

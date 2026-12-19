#!/usr/bin/env python
"""Positive control of the fixed-state probe on statsC (Appendix D.2): aggregation.

Reads the probe CSVs written by scripts/m4_positive_control.sh and computes, with the SAME code as
the Prompt-DT fixed-state readouts (aggregate_probes.Geom.metrics / read_probe / msd), per
family and arm, mean and sd over seeds of
    cv_r2, slope_inside, slope_below/above, band means, per-band gains, gain_beyond (pooled).
The Prompt-DT reference arms are read again from the probe CSVs of the Prompt-DT readouts, unchanged.
The prediction and the reading rules were written before the runs.
Writes <out>/m4_long.csv, <out>/m4_summary.json and <out>/m4_summary.md (default <out>:
$HULLSNAP_DATA/positive_control/agg, where the two tables of the positive control read m4_summary.json).
"""
import argparse, csv, json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, 'scripts'))
import aggregate_probes as E  # noqa: E402

M4 = os.path.join(os.environ.get('HULLSNAP_DATA', 'results'), 'positive_control')
TF, AN = M4 + '/analysis_tf', M4 + '/analysis'
ARMS = [
    ('statsC_tf_t04', TF, 'probe_rollout_statsC_seed{s}_few_shot_t0-4.csv', 'statsC teacher-forced, t in [0,4] (PRIMARY)'),
    ('statsC_tf', TF, 'probe_rollout_statsC_seed{s}_few_shot.csv', 'statsC teacher-forced, full replay'),
    ('statsC_act_t0', AN, 'probe_rollout_statsC_seed{s}_crtg_few_shot_t0-0.csv', 'statsC acting, constant RTG, first step t=0'),
    ('statsC_act_t04', AN, 'probe_rollout_statsC_seed{s}_crtg_few_shot_t0-4.csv', 'statsC acting, constant RTG, t in [0,4]'),
    ('statsC_act', AN, 'probe_rollout_statsC_seed{s}_crtg_few_shot.csv', 'statsC acting, constant RTG, full episode'),
    ('statsC_tf_zs_t04', TF, 'probe_rollout_statsC_seed{s}_zero_shot_t0-4.csv', 'control: statsC teacher-forced, prompt removed, t in [0,4]'),
    ('statsC_tf_zs', TF, 'probe_rollout_statsC_seed{s}_zero_shot.csv', 'control: statsC teacher-forced, prompt removed, full replay'),
    ('pdt_tf_t04', E.REB_TF, 'probe_rollout_pdt_seed{s}_iter100000_few_shot_t0-4.csv', 'reference: Prompt-DT teacher-forced, t in [0,4]'),
    ('pdt_tf', E.REB_TF, 'probe_rollout_pdt_seed{s}_iter100000_few_shot.csv', 'reference: Prompt-DT teacher-forced, full replay'),
    ('pdt_act_t0', E.REB_AN, 'probe_rollout_pdt_seed{s}_crtg_few_shot_t0-0.csv', 'reference: Prompt-DT acting, constant RTG, first step'),
    ('pdt_tf_zs', E.REB_TF, 'probe_rollout_pdt_seed{s}_iter100000_zero_shot.csv', 'reference control: Prompt-DT teacher-forced, prompt removed'),
]
GATE, SAT, EXT = 0.70, 0.3, 0.7


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=M4 + '/agg')
    ap.add_argument('--families', nargs='+', default=['cheetah-vel-custom', 'ant-dir-custom'])
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2, 3, 4, 5])
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    long_rows, summary, md = [], {}, ['# Positive control of the fixed-state probe (statsC)', '', 'Arms:'] + [f'- `{k}`: {d}' for k, _, _, d in ARMS]
    for fam in a.families:
        g = E.Geom(fam, json.load(open(os.path.join(E.DATA, fam, 'manifest.json'))))
        summary[fam] = {'kind': g.kind, 'hull_u': list(g.hull_u), 'arms': {}}
        lo, hi = g.hull_u
        md += [f'\n## {fam} ({g.kind}), hull in probe space [{lo:.3f}, {hi:.3f}]\n',
               '| arm | n | CV R\u00b2 | L0 R\u00b2 | in | below | above | mod\u2193 | mod\u2191 | ext\u2193 | ext\u2191 | gain\u2193mod | gain\u2191mod | gain\u2193ext | gain\u2191ext | gain_beyond | per-seed gain_beyond |',
               '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
        for key, root, pat, desc in ARMS:
            per_seed = {}
            for s in a.seeds:
                p = os.path.join(root, fam, pat.format(s=s))
                if not os.path.exists(p):
                    continue
                r = E.read_probe(p)
                if r is None:
                    print(f'[skip truncated] {p}', file=sys.stderr); continue
                meta, est = r
                m = dict(meta)
                m.update(g.metrics(est['headline']))
                m.update({'l0_' + k: v for k, v in g.metrics(est['layer0']).items()})
                per_seed[s] = m
                long_rows += [{'family': fam, 'arm': key, 'seed': s, 'metric': k, 'value': v} for k, v in m.items()]
            if not per_seed:
                continue
            keys = sorted({k for m in per_seed.values() for k in m})
            agg = {k: list(E.msd([m.get(k) for m in per_seed.values()])) for k in keys}
            agg.update(n_seeds=len(per_seed), seeds=sorted(per_seed), desc=desc,
                       per_seed_gain_beyond={str(s): per_seed[s].get('gain_beyond') for s in sorted(per_seed)},
                       per_seed_cv_r2={str(s): per_seed[s].get('cv_r2') for s in sorted(per_seed)})
            summary[fam]['arms'][key] = agg

            def f(k):
                return '' if k not in agg or agg[k][2] == 0 else f'{agg[k][0]:+.3f} \u00b1 {agg[k][1]:.3f}'

            def bm(sp, side):
                k = f'mean_{sp}_{side}'
                return '' if k not in agg or agg[k][2] == 0 else f'{agg[k][0]:.2f}\u00b1{agg[k][1]:.2f} ({agg[f"true_{sp}_{side}"][0]:.2f})'
            md.append(f"| {key} | {agg['n_seeds']} | {f('cv_r2')} | {f('l0_r2')} | {f('slope_inside')} | {f('slope_below')} | {f('slope_above')} | "
                      f"{bm('moderate','below')} | {bm('moderate','above')} | {bm('extreme','below')} | {bm('extreme','above')} | "
                      f"{f('gain_moderate_below')} | {f('gain_moderate_above')} | {f('gain_extreme_below')} | {f('gain_extreme_above')} | {f('gain_beyond')} | "
                      + ' '.join(f'{v:+.2f}' for v in agg['per_seed_gain_beyond'].values()) + ' |')
        prim = summary[fam]['arms'].get('statsC_tf_t04')
        if prim:
            r2, gain = prim['cv_r2'][0], prim['gain_beyond'][0]
            verdict = ('gate not passed' if r2 < GATE else 'extrapolation (>= 0.7)' if gain >= EXT
                       else 'saturation (<= 0.3)' if gain <= SAT else 'partial recovery')
            summary[fam]['primary'] = {'arm': 'statsC_tf_t04', 'cv_r2': r2, 'gain_beyond': gain, 'n_seeds': prim['n_seeds'], 'verdict': verdict}
            md.append(f"\nPrimary (statsC, teacher-forced, t <= 4): CV R\u00b2 {r2:.3f}, pooled gain {gain:.3f} over {prim['n_seeds']} seeds -> **{verdict}**")
    with open(os.path.join(a.out, 'm4_long.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=['family', 'arm', 'seed', 'metric', 'value']); w.writeheader(); w.writerows(long_rows)
    json.dump(summary, open(os.path.join(a.out, 'm4_summary.json'), 'w'), indent=1)
    open(os.path.join(a.out, 'm4_summary.md'), 'w').write('\n'.join(md) + '\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main()

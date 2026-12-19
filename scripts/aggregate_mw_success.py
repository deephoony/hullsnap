#!/usr/bin/env python
"""E7: MetaWorld success-rate / return by split for the constant return-to-go rollouts.
Reads rollouts_<run>/rollout_few_shot.json (per_task_success_rate, per_task_return_mean) and
averages per split across tasks and seeds. MW protocol: moderate is the OOD band (extreme shown for info).
Output: <out>/mw_success_summary.{md,json}
"""
import argparse, json, os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'scripts')); sys.path.insert(0, ROOT)
from aggregate_probes import msd, PAPER_AN, REB_AN, DATA  # noqa
from hullsnap.dt_common import load_manifest_splits  # noqa

MW = ['mw-reach', 'mw-reach-wall', 'mw-push', 'mw-pick-place', 'mw-plate-slide', 'mw-soccer']
ARMS = [
    ('paper_pdt', PAPER_AN, 'rollouts_pdt_seed{s}_iter100000/rollout_few_shot.json', 'paper Prompt-DT S (per-task RTG)'),
    ('paper_dpt', PAPER_AN, 'rollouts_dpt_seed{s}_iter100000/rollout_few_shot.json', 'paper mini-DPT S'),
    ('e2_pdt_crtg', REB_AN, 'rollouts_pdt_seed{s}_crtg/rollout_few_shot.json', 'Prompt-DT S, constant RTG (re-rollout)'),
    ('e3_pdtM_crtg', REB_AN, 'rollouts_pdtM_seed{s}_crtg/rollout_few_shot.json', 'Prompt-DT M (6L/256), constant RTG'),
    ('e3_dptM', REB_AN, 'rollouts_dptM_seed{s}/rollout_few_shot.json', 'mini-DPT M (8L/256)'),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.join(os.environ.get('HULLSNAP_DATA', 'results'), 'rebuttal', 'agg'))
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2, 3, 4, 5])
    ap.add_argument('--families', nargs='+', default=MW)
    a = ap.parse_args()
    summary, md = {}, ['# MW success / return by split', '', __doc__]
    for fam in a.families:
        man = json.load(open(os.path.join(DATA, fam, 'manifest.json')))
        splits = load_manifest_splits(man)
        split_of = {t: s for s, ids in splits.items() for t in ids}
        summary[fam] = {}
        md.append(f'\n## {fam}\n')
        md.append('| arm | n | succ train | succ moderate | succ extreme | ret train | ret moderate | ret extreme |')
        md.append('|---|---|---|---|---|---|---|---|')
        for key, root, pat, desc in ARMS:
            per_seed = {}
            for s in a.seeds:
                p = os.path.join(root, fam, pat.format(s=s))
                if not os.path.exists(p):
                    continue
                j = json.load(open(p))
                succ, ret = j.get('per_task_success_rate'), j.get('per_task_return_mean')
                m = {}
                for sp in ('train', 'moderate', 'extreme'):
                    ids = [str(t) for t in splits[sp]]
                    if succ:
                        v = [succ[t] for t in ids if t in succ]
                        if v:
                            m[f'succ_{sp}'] = float(np.mean(v))
                    if ret:
                        v = [ret[t] for t in ids if t in ret]
                        if v:
                            m[f'ret_{sp}'] = float(np.mean(v))
                if m:
                    per_seed[s] = m
            if not per_seed:
                continue
            keys = sorted({k for mm in per_seed.values() for k in mm})
            agg = {k: msd([mm.get(k) for mm in per_seed.values()]) for k in keys}
            agg['n_seeds'] = len(per_seed); agg['desc'] = desc
            summary[fam][key] = {k: (list(v) if isinstance(v, tuple) else v) for k, v in agg.items()}

            def f(k, fmt):
                if k not in agg or agg[k][2] == 0:
                    return ''
                return (fmt + '\u00b1' + fmt).format(agg[k][0], agg[k][1])
            md.append(f"| {key} | {agg['n_seeds']} | {f('succ_train','{:.2f}')} | {f('succ_moderate','{:.2f}')} | {f('succ_extreme','{:.2f}')} | "
                      f"{f('ret_train','{:.0f}')} | {f('ret_moderate','{:.0f}')} | {f('ret_extreme','{:.0f}')} |")
    json.dump(summary, open(os.path.join(a.out, 'mw_success_summary.json'), 'w'), indent=1)
    open(os.path.join(a.out, 'mw_success_summary.md'), 'w').write('\n'.join(md) + '\n')
    print('\n'.join(md[3:]))


if __name__ == '__main__':
    main()

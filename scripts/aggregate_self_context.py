#!/usr/bin/env python
"""Aggregation of the self-context agents of Appendix G.7 on HalfCheetah-Vel.

AD and DPT, and their mixture-of-experts variants, condition on episodes they collect in the
test task itself. They were trained and rolled out with a separate code base, which is not
part of this repository. This script is the aggregation step only: it reads the per-task outputs
of those rollouts and applies the geometry of the paper's other behavior readouts (slopes
inside, below and above the hull, band means, pooled gain; aggregate_probes.Geom) with
the agents' own training hull [1.1, 2.9] m/s.

Rollout protocol (as run): every one of the 40 tasks from an empty context, ten trials of ten
episodes (five trials for the mixture-of-experts variants), env seed fixed per task and trial;
AD conditions on the episode in progress and on up to four of its completed episodes, sorted by
return, DPT on its previous episode, held fixed during the next one, with an empty prompt in the
first. The achieved speed is obs[8] (the forward velocity) averaged over t >= 100 of an episode.

Inputs, one directory per agent and seed, <in_root>/<arm>_seed<k>/:
  per_task.csv          one row per task: the agents' split, and the return and achieved
                        speed of each window (last5 = episodes 5 to 9, last1 = episode 9,
                        ep0 = the first episode, all = every episode), averaged over trials
  steady_velocity.csv   one row per task, trial and episode: the achieved steady speed of
                        that episode (float32, as the rollout logged it)

Splits, in the agents' own terms:
  train     the fifteen training speeds, absolute ids 10, 12, 13, 15 to 18, 20 to 23, 25 to 28
  heldin    the in-hull held-out speeds, ids 11, 14, 19, 24
  edge      id 29 (3.0 m/s, 0.1 m/s beyond their hull edge), reported in its own column and left
            out of the slopes and the pooled gain, so that the out-of-hull set is the same twenty
            tasks as everywhere else in the paper
  moderate  the near bands, ids 5 to 9 and 30 to 34
  extreme   the far bands, ids 0 to 4 and 35 to 39
Task parameters: theta_i = np.linspace(0.1, 4.0, 40)[i] m/s.

Readouts (column of per_task.csv, or from steady_velocity.csv):
  behavior         achieved steady speed, last five episodes (the readout of the paper)
  behav_last1      the last episode only
  behav_ep0        the first episode, before any context exists
  behav_all_last5  full-episode mean speed, last five episodes
  behav_median     per task, the median over trials of the last-five steady speed
  behav_moving     per task, the mean over the trials whose last-five steady speed is at least
                   0.2 m/s (a filter chosen after seeing trials in which the agent stands still;
                   biased upward for targets at or below 0.2 m/s)
Every +- is the population sd (ddof 0) across seeds. The reference rows of Prompt-DT and mini-DPT
are copied from behavior_summary.json (hull [1.1, 3.0] m/s).

Usage:
  python scripts/aggregate_self_context.py --in_root <dir> --agg <dir with behavior_summary.json> --out <dir>
Writes <out>/t1_long.csv, <out>/t1_summary.json and <out>/t1_summary.md.
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

FAMILY = 'cheetah-vel-custom'
VEL_IDX = 8            # obs[8] = qvel[0], the forward velocity
STEADY_T = 100
N_TASKS = 40
WINDOWS = ('last5', 'last1', 'ep0', 'all')
HS_TRAIN = list(range(10, 30))
HS_MODERATE = list(range(5, 10)) + list(range(30, 35))
HS_EXTREME = list(range(0, 5)) + list(range(35, 40))
SPLITS = {'train': [10, 12, 13, 15, 16, 17, 18, 20, 21, 22, 23, 25, 26, 27, 28],
          'heldin': [11, 14, 19, 24],
          'edge': [29],
          'moderate': HS_MODERATE,
          'extreme': HS_EXTREME}
ARMS = [
    ('ad', 'AD (3L/256, self-context, buffer sorted by return, 4+1 episodes)'),
    ('dpt', 'DPT (4L/128, self-context, previous episode as frozen prompt)'),
    ('t2mir_ad', 'AD + MoE (T2MIR-AD release config)'),
    ('t2mir_dpt', 'DPT + MoE (T2MIR-DPT release config)'),
]
STATIONARY_V = 0.2     # a trial whose last-five steady speed is below this stands still
READOUTS = {'behavior': 'achieved_vel_steady_mean_last5',      # main readout: steady, last five episodes
            'behav_last1': 'achieved_vel_steady_mean_last1',
            'behav_ep0': 'achieved_vel_steady_mean_ep0',       # no context yet: the agent's prior
            'behav_all_last5': 'achieved_vel_mean_last5'}


def theta_of(tid):
    return float(np.linspace(0.1, 4.0, N_TASKS)[tid])


def split_of_map(splits):
    return {t: s for s, ids in splits.items() for t in ids}


def load_steady(path, n_trials, n_ep):
    """(task, trial, episode) float32 array of achieved steady speeds, NaN where absent."""
    vs = np.full((N_TASKS, n_trials, n_ep), np.nan, np.float32)
    for r in csv.DictReader(open(path, newline='')):
        vs[int(r['task_id']), int(r['trial']), int(r['episode'])] = np.float32(float(r['vel_steady']))
    return vs


def aggregate(in_root, agg_root, out, seeds):
    from aggregate_probes import Geom, msd  # noqa: E402  (the geometry of every behavior readout)
    splits = {k: list(v) for k, v in SPLITS.items()}
    lo, hi = theta_of(min(splits['train'])), theta_of(max(splits['train']))
    # manifest of the agents' own geometry: the same 40 task parameters, their hull and splits
    man = {'theta': [[theta_of(t)] for t in range(N_TASKS)], 'hull': {'type': 'interval', 'bounds': [lo, hi]},
           'task_modes': {k: list(v) for k, v in splits.items()}}
    g = Geom(FAMILY, man)
    edge_ids = set(splits['edge'])

    os.makedirs(out, exist_ok=True)
    summary, long_rows, md = {}, [], []
    md.append(f'# Self-context agents (AD / DPT), beyond-hull behavior, {FAMILY}\n')
    md.append(__doc__.split('Inputs, one directory')[0].strip() + '\n')
    md.append(f'Hull of the self-context agents = [{lo:.2f}, {hi:.2f}] (15 training tasks). '
              f'inside = absolute ids {min(splits["train"])}..{max(splits["train"])} (train + heldin {splits["heldin"]}); '
              f'absolute {splits["edge"]} (theta 3.0, 0.1 beyond the edge) is EXCLUDED from the slope/gain pools '
              f'so the beyond-hull set is the paper\'s 20 out-of-hull tasks, and reported in its own column. '
              f'Band means are achieved speeds (true band mean in parentheses). gain_beyond = mean(achieved - edge)/mean(true - edge) pooled over both sides, both bands; '
              f'0 = pinned at the edge, 1 = full tracking. Prompt-DT reference rows use hull [1.10, 3.00].\n')
    md.append('| arm | readout | n | in | heldin | below | above | mod below | mod above | ext below | ext above | gain_beyond | theta=3.0 | ret train | ret mod | ret ext |')
    md.append('|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|')
    for key, desc in ARMS:
        per_seed = {}
        for s in seeds:
            run = os.path.join(in_root, f'{key}_seed{s}')
            p = os.path.join(run, 'per_task.csv')
            if not os.path.exists(p):
                continue
            rows = list(csv.DictReader(open(p, newline='')))
            m = {}
            for rd, col in READOUTS.items():
                hat = {int(r['task_id']): np.array([float(r[col])]) for r in rows
                       if r.get(col, '') not in ('', 'nan') and int(r['task_id']) not in edge_ids}
                if not hat:
                    continue
                for k, v in g.metrics(hat).items():
                    m[f'{rd}:{k}'] = v
                for r in rows:
                    if int(r['task_id']) in edge_ids:
                        m[f'{rd}:edge_{r["task_id"]}'] = float(r[col])
            # robust readouts from the per-trial steady speeds (these agents have a failure mode
            # in which they stand still for a whole trial, which drags the trial means):
            #   behav_median = per task, median over trials of the last-five steady speed
            #   behav_moving = per task, mean over trials whose last-five steady speed >= STATIONARY_V
            n_trials, n_ep = int(rows[0]['n_trials']), int(rows[0]['n_episodes'])
            vs = load_steady(os.path.join(run, 'steady_velocity.csv'), n_trials, n_ep)   # (task, trial, episode)
            tr = vs[:, :, max(0, vs.shape[2] - 5):].mean(axis=2)           # (task, trial) last five
            m['stationary_frac_inside'] = float(np.mean(tr[min(splits['train']):max(splits['train']) + 1] < STATIONARY_V))
            m['stationary_frac_beyond'] = float(np.mean(tr[HS_MODERATE + HS_EXTREME] < STATIONARY_V))
            for rd, fn in (('behav_median', lambda x: np.median(x)),
                           ('behav_moving', lambda x: x[x >= STATIONARY_V].mean() if np.any(x >= STATIONARY_V) else np.nan)):
                hat = {t: np.array([float(fn(tr[t]))]) for t in range(N_TASKS)
                       if t not in edge_ids and np.isfinite(fn(tr[t]))}
                for k, v in g.metrics(hat).items():
                    m[f'{rd}:{k}'] = v
                for t in edge_ids:
                    m[f'{rd}:edge_{t}'] = float(fn(tr[t]))
            for sp in ('train', 'heldin', 'edge', 'moderate', 'extreme'):
                rr = [r for r in rows if r['split'] == sp]
                if rr:
                    for w in WINDOWS:
                        m[f'ret_{sp}_{w}'] = float(np.mean([float(r[f'return_mean_{w}']) for r in rr]))
            per_seed[s] = m
            for k, v in m.items():
                long_rows.append({'family': FAMILY, 'arm': key, 'seed': s, 'metric': k, 'value': v})
        if not per_seed:
            continue
        keys = sorted({k for mm in per_seed.values() for k in mm})
        agg = {k: msd([mm.get(k) for mm in per_seed.values()]) for k in keys}
        agg['n_seeds'] = len(per_seed); agg['seeds'] = sorted(per_seed); agg['desc'] = desc
        summary[key] = {k: (list(v) if isinstance(v, tuple) else v) for k, v in agg.items()}

        def f(k, fmt='{:+.3f}'):
            if k not in agg or agg[k][2] == 0:
                return ''
            return (fmt + ' +- {:.3f}').format(agg[k][0], agg[k][1])

        def bm(rd, sp, side):
            k = f'{rd}:mean_{sp}_{side}'
            if k not in agg or agg[k][2] == 0:
                return ''
            return f'{agg[k][0]:.2f}+-{agg[k][1]:.2f} ({agg[f"{rd}:true_{sp}_{side}"][0]:.2f})'
        for rd in list(READOUTS) + ['behav_median', 'behav_moving']:
            if f'{rd}:slope_inside' not in agg:
                continue
            w = 'last5' if rd != 'behav_ep0' else 'ep0'
            md.append(f"| {key} | {rd} | {agg['n_seeds']} | {f(rd + ':slope_inside')} | {f(rd + ':slope_heldin')} | {f(rd + ':slope_below')} | {f(rd + ':slope_above')} | "
                      f"{bm(rd, 'moderate', 'below')} | {bm(rd, 'moderate', 'above')} | {bm(rd, 'extreme', 'below')} | {bm(rd, 'extreme', 'above')} | "
                      f"{f(rd + ':gain_beyond')} | {f(rd + ':edge_29', '{:.2f}')} | {f('ret_train_' + w, '{:.0f}')} | {f('ret_moderate_' + w, '{:.0f}')} | {f('ret_extreme_' + w, '{:.0f}')} |")

    # reference rows: Prompt-DT S / mini-DPT S behavior of the paper (hull [1.1, 3.0])
    ref_p = os.path.join(agg_root, 'behavior_summary.json')
    if os.path.exists(ref_p):
        ref = json.load(open(ref_p)).get(FAMILY, {})
        for key, label in (('paper_pdt', 'PDT-S (paper, offline prompt, hull [1.1,3.0])'), ('paper_dpt', 'DPT-S (paper, offline prompt, hull [1.1,3.0])')):
            r = ref.get(key)
            if not r:
                continue
            summary[f'ref_{key}'] = r

            def rf(k, fmt='{:+.3f}'):
                v = r.get(k)
                return (fmt + ' +- {:.3f}').format(v[0], v[1]) if v and v[2] else ''

            def rbm(sp, side):
                v = r.get(f'behavior:mean_{sp}_{side}')
                return f'{v[0]:.2f}+-{v[1]:.2f} ({r[f"behavior:true_{sp}_{side}"][0]:.2f})' if v else ''
            md.append(f"| {label} | behavior | {r['n_seeds']} | {rf('behavior:slope_inside')} |  | {rf('behavior:slope_below')} | {rf('behavior:slope_above')} | "
                      f"{rbm('moderate', 'below')} | {rbm('moderate', 'above')} | {rbm('extreme', 'below')} | {rbm('extreme', 'above')} | "
                      f"{rf('behavior:gain_beyond')} |  | {rf('ret_train', '{:.0f}')} | {rf('ret_moderate', '{:.0f}')} | {rf('ret_extreme', '{:.0f}')} |")
    # per-side gains: the pooled gain mixes two behaviors when an agent stops at one edge and
    # moves the wrong way on the other side, so each side and band is reported as well
    md.append('\n## Per-side gain = mean(achieved - edge)/mean(true - edge) (0 = pinned at the edge, 1 = tracks, < 0 = moves away from the requested side)\n')
    md.append('| arm | readout | n | gain mod below | gain ext below | gain mod above | gain ext above | stationary frac inside | stationary frac beyond |')
    md.append('|---|---|---|---|---|---|---|---|---|')
    side_keys = [('moderate', 'below'), ('extreme', 'below'), ('moderate', 'above'), ('extreme', 'above')]
    for key, _ in ARMS:
        if key not in summary:
            continue
        sm = summary[key]

        def sf(k, fmt='{:+.2f}'):
            v = sm.get(k)
            return (fmt + ' +- {:.2f}').format(v[0], v[1]) if v and v[2] else ''
        for rd in ('behavior', 'behav_median', 'behav_moving'):
            md.append(f'| {key} | {rd} | {sm["n_seeds"]} | ' + ' | '.join(sf(f'{rd}:gain_{sp}_{sd}') for sp, sd in side_keys)
                      + f' | {sf("stationary_frac_inside", "{:.2f}")} | {sf("stationary_frac_beyond", "{:.2f}")} |')
    for key in ('ref_paper_pdt', 'ref_paper_dpt'):
        r = summary.get(key)
        if not r:
            continue

        def rs(k):
            v = r.get(k)
            return f'{v[0]:+.2f} +- {v[1]:.2f}' if v and v[2] else ''
        md.append(f'| {key[4:]} (hull [1.1,3.0]) | behavior | {r["n_seeds"]} | ' + ' | '.join(rs(f'behavior:gain_{sp}_{sd}') for sp, sd in side_keys) + ' |  |  |')
    md.append('\nReadouts: behavior = steady-state forward velocity (obs[8], t >= 100) averaged over episodes 5-9 of every trial; '
              'behav_last1 = episode 9 only; behav_ep0 = episode 0 (empty context, the prior); '
              'behav_all_last5 = full-episode mean velocity. Returns are means over the same window. '
              'Prompt-DT reference returns are 5 few-shot episodes per task.\n')
    # per-task curves (seed-mean achieved speed against theta)
    md.append('\n## Seed-mean achieved steady velocity (last5) per task\n')
    md.append('| theta | ' + ' | '.join(k for k, _ in ARMS if k in summary) + ' |')
    md.append('|---|' + '---|' * len([k for k, _ in ARMS if k in summary]))
    per_task = {}
    for key, _ in ARMS:
        if key not in summary:
            continue
        vals = {}
        for s in summary[key]['seeds']:
            for r in csv.DictReader(open(os.path.join(in_root, f'{key}_seed{s}', 'per_task.csv'), newline='')):
                vals.setdefault(int(r['task_id']), []).append(float(r['achieved_vel_steady_mean_last5']))
        per_task[key] = {t: (float(np.mean(v)), float(np.std(v))) for t, v in vals.items()}
    for tid in range(N_TASKS):
        cells = []
        for key, _ in ARMS:
            if key in per_task and tid in per_task[key]:
                mu, sd = per_task[key][tid]
                cells.append(f'{mu:.2f}+-{sd:.2f}')
            elif key in summary:
                cells.append('')
        md.append(f'| {theta_of(tid):.1f} ({split_of_map(splits).get(tid, "")}) | ' + ' | '.join(cells) + ' |')
    # in-context dynamics: seed-mean steady speed per EPISODE, averaged over each band
    bands = [('ext below', [t for t in HS_EXTREME if t < 10]), ('mod below', [t for t in HS_MODERATE if t < 10]),
             ('inside', list(range(min(splits['train']), max(splits['train']) + 1))),
             ('mod above', [t for t in HS_MODERATE if t >= 30]), ('ext above', [t for t in HS_EXTREME if t >= 30])]
    band_keys = {'ext below': 'ext\u2193', 'mod below': 'mod\u2193', 'inside': 'inside',
                 'mod above': 'mod\u2191', 'ext above': 'ext\u2191'}   # key names of t1_summary.json
    md.append('\n## In-context dynamics: seed-mean achieved steady velocity per episode, band means (true band mean in parentheses)\n')
    dyn = {}
    for key, _ in ARMS:
        if key not in summary:
            continue
        per_ep = {}      # (tid, ep) -> list over seeds
        for s in summary[key]['seeds']:
            for r in csv.DictReader(open(os.path.join(in_root, f'{key}_seed{s}', 'per_task.csv'), newline='')):
                for e in range(int(r['n_episodes'])):
                    per_ep.setdefault((int(r['task_id']), e), []).append(float(r[f'vel_steady_ep{e}']))
        n_ep = 1 + max(e for _, e in per_ep)
        md.append(f'\n**{key}**\n')
        md.append('| band | ' + ' | '.join(f'ep{e}' for e in range(n_ep)) + ' |')
        md.append('|---|' + '---|' * n_ep)
        dyn[key] = {}
        for name, ids in bands:
            ids = [t for t in ids if (t, 0) in per_ep]
            if not ids:
                continue
            vals = [float(np.mean([np.mean(per_ep[(t, e)]) for t in ids])) for e in range(n_ep)]
            dyn[key][band_keys[name]] = vals
            md.append(f'| {name} ({np.mean([theta_of(t) for t in ids]):.2f}) | ' + ' | '.join(f'{v:.2f}' for v in vals) + ' |')
    summary['_dynamics_band_mean_per_episode'] = dyn
    summary['_per_task_last5'] = {k: {str(t): v for t, v in d.items()} for k, d in per_task.items()}
    summary['_protocol'] = {'hull': [lo, hi], 'splits': splits, 'readouts': READOUTS, 'vel_obs_index': VEL_IDX, 'steady_t': STEADY_T}
    with open(os.path.join(out, 't1_long.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=['family', 'arm', 'seed', 'metric', 'value']); w.writeheader(); w.writerows(long_rows)
    with open(os.path.join(out, 't1_summary.json'), 'w') as fh:
        json.dump(summary, fh, indent=1)
    with open(os.path.join(out, 't1_summary.md'), 'w') as fh:
        fh.write('\n'.join(md) + '\n')
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--in_root', required=True, help='directory with <arm>_seed<k>/ per-task outputs')
    ap.add_argument('--agg', required=True, help='directory with behavior_summary.json (reference rows)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2, 3, 4, 5])
    a = ap.parse_args()
    aggregate(a.in_root, a.agg, a.out, a.seeds)
    print(f'wrote {os.path.join(a.out, "t1_summary.json")}, t1_long.csv and t1_summary.md')


if __name__ == '__main__':
    main()

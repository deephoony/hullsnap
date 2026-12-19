#!/usr/bin/env python
"""T3: statsC negative control on the five families that Appendix D excluded
from the manipulation experiment (mw-push, hopper-mass, hopper-friction, walker-mass, walker-friction).

For each family the Prompt-DT of the main results (control; E1a cells `pdt_seed<k>_crtg`) and the newly trained
statsC arm (`statsC_seed<k>_crtg`, same constant-RTG few_shot protocol) are read side by side:
  id_attain       train-task return / per-task expert return (meta.json), mean over train tasks, from the
                  constant-RTG acting rollout (gate 0.80); id_attain_log = same from the trainer's final
                  per-task-RTG eval in log.jsonl
  cv_r2 / l0_r2   probe_rollout.py headline-layer task-level CV R^2 on train tasks (gate 0.70) / layer-0 control
  slope_inside    in-hull slope of the decoded estimate (1-D: log-multiplier space; MW: band-axis OLS)
  gain_beyond     1-D: pooled beyond-hull gain (0 = snap at the edge, 1 = recovered), probe (full episode,
                  t in [0,4]) and action inversion (u_hat_soft, few_shot); MW: box-edge frac / cross on the
                  moderate band (probe and inversion)
  returns         mean return per split (few_shot); MW also success rate per split
  n_params        trainable parameters (model.parameters() of the UnifiedDT rebuilt from model_final.pt; buffers excluded,
                  the paper's 3,810,480 figure included them). Arms differ only by the per-family state/action
                  embedding rows (385 per obs dim and per act dim); paper statsC arms on this basis: cheetah
                  664,747, ant-dir 668,220, mw-reach 670,153 (state-dict float counts are 5/7/9 higher).
Reuses Geom / read_probe / msd from aggregate_probes.py (unchanged).
Writes <out>/t3_summary.md, <out>/t3_summary.json, <out>/t3_long.csv
"""
import argparse, csv, json, os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'scripts')); sys.path.insert(0, ROOT)
from aggregate_probes import Geom, msd, read_probe, REB_AN, DATA  # noqa
from hullsnap.dt_common import load_manifest_splits  # noqa

FAMILIES = ['hopper-mass', 'hopper-friction', 'walker-mass', 'walker-friction', 'mw-push']
# checkpoint directories (their log.jsonl training logs give the attainment of each run; not in this repository)
PAPER_CK = os.environ.get('HULLSNAP_CKPTS', 'checkpoints')
REB_CK = os.path.join(os.environ.get('HULLSNAP_CKPTS', 'checkpoints'), 'revision')
ARMS = [
    ('control_pdt', 'pdt_seed{s}_crtg', PAPER_CK, 'pdt_seed{s}',
     'control: submitted Prompt-DT S (3L/128), constant RTG = train-mean expert return (E1a cells)'),
    ('statsC', 'statsC_seed{s}_crtg', REB_CK, 'statsC_seed{s}',
     'T3: statsC (context_z + stats, Appendix D statistic chosen on train tasks only), same protocol'),
]
GATE_ID, GATE_PROBE = 0.80, 0.70


def final_eval(log_path):
    ev = None
    if not os.path.exists(log_path):
        return None
    for line in open(log_path):
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get('type') == 'eval':
            ev = r
    return ev


def n_float_params(ckpt_path):
    """Trainable parameter count of a train_pdt.py checkpoint = sum over model.parameters() of the
    UnifiedDT rebuilt from the checkpoint args (buffers such as the GPT-2 attention masks and the
    stats encoder's de-normalization constants are excluded)."""
    if not os.path.exists(ckpt_path):
        return float('nan')
    import torch
    from hullsnap.dt_common import build_unified_dt
    ck = torch.load(ckpt_path, map_location='cpu')
    sd = ck['model']
    obs_dim = sd['embed_state.weight'].shape[1]; act_dim = sd['embed_action.weight'].shape[1]
    max_ep_len = sd['embed_timestep.weight'].shape[0]
    model = build_unified_dt(ck['args'], obs_dim, act_dim, max_ep_len)
    return int(sum(p.numel() for p in model.parameters()))


def attain(per_task, expert, train_ids):
    v = [float(per_task[str(t)]) / expert[t] for t in train_ids if str(t) in per_task and expert.get(t)]
    if not v:
        return float('nan'), float('nan')
    return float(np.mean(v)), float(np.mean([x >= GATE_ID for x in v]))


def read_inversion(path, g):
    """few_shot rows -> ({tid: vec in Geom space}, top1_train, ret per split)."""
    if not os.path.exists(path):
        return None
    rows = [r for r in csv.DictReader(open(path, newline='')) if r['mode'] == 'few_shot']
    if not rows:
        return None
    hat = {}
    for r in rows:
        t = int(r['task_id'])
        if g.kind == '1d':
            col = 'u_hat_soft_mean_0' if r.get('u_hat_soft_mean_0', '') != '' else 'theta_hat_soft_mean_0'
            hat[t] = np.array([float(r[col])])
        else:
            d = sum(1 for k in r if k.startswith('theta_hat_soft_mean_'))
            hat[t] = np.array([float(r[f'theta_hat_soft_mean_{j}']) for j in range(d)])
    top1 = np.mean([float(r['top1_hit_rate']) for r in rows if r['split'] == 'train'])
    return hat, float(top1)


def cell(fam, g, man, meta, run, ck_root, ck_leaf, s):
    root = os.path.join(REB_AN, fam)
    rd = os.path.join(root, f'rollouts_{run}')
    fs = os.path.join(rd, 'rollout_few_shot.json')
    if not os.path.exists(fs):
        return None
    splits = g.splits
    expert = {int(k): float(v['expert_return']) for k, v in meta['per_task'].items()}
    m = {}
    j = json.load(open(fs))
    ret, succ = j.get('per_task_return_mean') or {}, j.get('per_task_success_rate') or {}
    for sp in ('train', 'moderate', 'extreme'):
        ids = [str(t) for t in splits[sp]]
        v = [ret[t] for t in ids if t in ret]
        if v:
            m[f'ret_{sp}'] = float(np.mean(v))
        v = [succ[t] for t in ids if t in succ]
        if v:
            m[f'succ_{sp}'] = float(np.mean(v))
    m['id_attain'], m['id_pass_frac'] = attain(ret, expert, splits['train'])
    ev = final_eval(os.path.join(ck_root, fam, ck_leaf, 'log.jsonl'))
    if ev and 'train' in ev:
        m['id_attain_log'], _ = attain(ev['train']['per_task'], expert, splits['train'])
        for sp in ('moderate', 'extreme'):
            if sp in ev:
                m[f'ret_{sp}_log'] = float(ev[sp]['return_mean'])
        m['ret_train_log'] = float(ev['train']['return_mean'])
    m['n_params'] = n_float_params(os.path.join(ck_root, fam, ck_leaf, 'model_final.pt'))
    zs = os.path.join(rd, 'rollout_zero_shot.json')
    if os.path.exists(zs):
        jz = json.load(open(zs)); rz = jz.get('per_task_return_mean') or {}
        v = [rz[str(t)] for t in splits['train'] if str(t) in rz]
        if v:
            m['ret_train_zs'] = float(np.mean(v))
    # probes: full episode (headline), t in [0,4], zero-shot control
    for tag, suf in (('', '_few_shot'), ('_t04', '_few_shot_t0-4'), ('_t0', '_few_shot_t0-0'), ('_zs', '_zero_shot')):
        p = os.path.join(root, f'probe_rollout_{run}{suf}.csv')
        if not os.path.exists(p):
            continue
        r = read_probe(p)
        if r is None:
            continue
        pm, est = r
        m[f'cv_r2{tag}'] = pm['cv_r2']; m[f'l0_r2{tag}'] = pm['l0_r2']
        if tag in ('', '_t04'):
            for k, v in g.metrics(est['headline']).items():
                m[f'probe{tag}:{k}'] = v
            if tag == '':
                for k, v in g.metrics(est['layer0']).items():
                    m[f'probe_l0:{k}'] = v
    inv = read_inversion(os.path.join(root, f'inversion_{run}.csv'), g)
    if inv:
        hat, top1 = inv
        m['top1_train'] = top1
        for k, v in g.metrics(hat).items():
            m[f'inv:{k}'] = v
    return m


def params_line(per_arm):
    parts = []
    for key, agg in per_arm.items():
        if 'n_params' in agg and agg['n_params'][2]:
            mean, sd, n = agg['n_params']
            parts.append(f'{key} {int(round(mean)):,}' + ('' if sd < 0.5 else f' (sd {sd:.0f})'))
    if not parts:
        return ''
    return ('\nTrainable parameters (model.parameters(), rebuilt from model_final.pt): ' + '; '.join(parts) +
            '. Paper statsC arms on the same basis: cheetah 664,747, ant-dir 668,220, mw-reach 670,153 '
            '(state-dict float counts 664,752 / 668,227 / 670,162 add the 3 per-layer masked_bias scalars and the '
            'stats encoder de-norm buffers); differences between families are the state/action embedding rows only '
            '(385 per obs dim and per act dim). The paper text figure 3,810,480 included the non-float GPT-2 '
            'attention-mask buffers.\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.join(os.environ.get('HULLSNAP_DATA', 'results'), 'rebuttal', 'agg'))
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2, 3, 4, 5])
    ap.add_argument('--families', nargs='+', default=FAMILIES)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    long_rows, summary, md = [], {}, []
    for fam in a.families:
        man = json.load(open(os.path.join(DATA, fam, 'manifest.json')))
        meta = json.load(open(os.path.join(DATA, fam, 'meta.json')))
        g = Geom(fam, man)
        summary[fam] = {'kind': g.kind, 'arms': {}, 'per_seed': {}}
        per_arm = {}
        for key, pat, ck_root, ck_leaf, desc in ARMS:
            per_seed = {}
            for s in a.seeds:
                m = cell(fam, g, man, meta, pat.format(s=s), ck_root, ck_leaf.format(s=s), s)
                if m is None:
                    continue
                per_seed[s] = m
                for k, v in m.items():
                    long_rows.append({'family': fam, 'arm': key, 'seed': s, 'metric': k, 'value': v})
            if not per_seed:
                continue
            keys = sorted({k for mm in per_seed.values() for k in mm})
            agg = {k: msd([mm.get(k) for mm in per_seed.values()]) for k in keys}
            agg['n_seeds'] = len(per_seed); agg['seeds'] = sorted(per_seed); agg['desc'] = desc
            per_arm[key] = agg
            summary[fam]['arms'][key] = {k: (list(v) if isinstance(v, tuple) else v) for k, v in agg.items()}
            summary[fam]['per_seed'][key] = {str(s): mm for s, mm in per_seed.items()}

        def f(agg, k, fmt='{:+.3f}'):
            if k not in agg or agg[k][2] == 0:
                return ''
            return (fmt + ' \u00b1 ' + fmt.replace('+', '')).format(agg[k][0], agg[k][1])

        def gate(agg, k, thr):
            if k not in agg or agg[k][2] == 0:
                return ''
            return 'pass' if agg[k][0] >= thr else 'FAIL'
        md.append(f'\n## {fam}  ({g.kind})\n')
        if g.kind == '1d':
            lo, hi = g.hull_u
            md.append(f'hull (log_1.5 multiplier space) [{lo:.3f}, {hi:.3f}]. Gates: ID attainment >= {GATE_ID}, probe CV R^2 >= {GATE_PROBE}. gain_beyond: 0 = snap at hull edge, 1 = recovered.\n')
            md.append('| arm | n | ID attain (crtg) | ID attain (log) | ID gate | CV R\u00b2 | L0 R\u00b2 | probe gate | in slope | probe gain_beyond | probe t0-4 gain_beyond | CV R\u00b2 t0-4 | inversion gain_beyond | top-1 train | ret train | ret mod | ret ext | CV R\u00b2 zero-shot |')
            md.append('|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|')
            for key, agg in per_arm.items():
                md.append(f"| {key} | {agg['n_seeds']} | {f(agg,'id_attain','{:.3f}')} | {f(agg,'id_attain_log','{:.3f}')} | {gate(agg,'id_attain',GATE_ID)} | "
                          f"{f(agg,'cv_r2')} | {f(agg,'l0_r2')} | {gate(agg,'cv_r2',GATE_PROBE)} | {f(agg,'probe:slope_inside')} | {f(agg,'probe:gain_beyond')} | "
                          f"{f(agg,'probe_t04:gain_beyond')} | {f(agg,'cv_r2_t04')} | {f(agg,'inv:gain_beyond')} | {f(agg,'top1_train','{:.2f}')} | "
                          f"{f(agg,'ret_train','{:.0f}')} | {f(agg,'ret_moderate','{:.0f}')} | {f(agg,'ret_extreme','{:.0f}')} | {f(agg,'cv_r2_zs')} |")
            md.append(params_line(per_arm))
            bands = '| arm | mod\u2193 | mod\u2191 | ext\u2193 | ext\u2191 | inv mod\u2193 | inv mod\u2191 | inv ext\u2193 | inv ext\u2191 |'
            md.append('\nBand means, decoded (true):\n'); md.append(bands); md.append('|---|---|---|---|---|---|---|---|---|')
            for key, agg in per_arm.items():
                def bm(pfx, sp, side):
                    k = f'{pfx}:mean_{sp}_{side}'
                    if k not in agg or agg[k][2] == 0:
                        return ''
                    return f'{agg[k][0]:.2f}\u00b1{agg[k][1]:.2f} ({agg[f"{pfx}:true_{sp}_{side}"][0]:.2f})'
                md.append(f"| {key} | {bm('probe','moderate','below')} | {bm('probe','moderate','above')} | {bm('probe','extreme','below')} | {bm('probe','extreme','above')} | "
                          f"{bm('inv','moderate','below')} | {bm('inv','moderate','above')} | {bm('inv','extreme','below')} | {bm('inv','extreme','above')} |")
            diffkeys = [('probe:gain_beyond', 'probe gain_beyond'), ('probe_t04:gain_beyond', 'probe t0-4 gain_beyond'), ('inv:gain_beyond', 'inversion gain_beyond')]
        else:
            md.append(f'band axis {man["band_axis"]}, train edge {g.edge:g}, outward dir {g.dir:+g}. MW protocol: moderate only (extreme for information). frac = box-edge frac (0 = at edge, 1 = recovered), cross = fraction of moderate tasks decoded past the edge.\n')
            md.append('| arm | n | ID attain (crtg) | ID attain (log) | ID gate | succ train | succ mod | succ ext | CV R\u00b2 | L0 R\u00b2 | probe gate | in-axis slope | probe frac mod | probe cross mod | probe t0-4 frac mod | inversion frac mod | inversion cross mod | top-1 train | ret train | ret mod | CV R\u00b2 zero-shot |')
            md.append('|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|')
            for key, agg in per_arm.items():
                md.append(f"| {key} | {agg['n_seeds']} | {f(agg,'id_attain','{:.3f}')} | {f(agg,'id_attain_log','{:.3f}')} | {gate(agg,'id_attain',GATE_ID)} | "
                          f"{f(agg,'succ_train','{:.2f}')} | {f(agg,'succ_moderate','{:.2f}')} | {f(agg,'succ_extreme','{:.2f}')} | {f(agg,'cv_r2')} | {f(agg,'l0_r2')} | {gate(agg,'cv_r2',GATE_PROBE)} | "
                          f"{f(agg,'probe:slope_inside')} | {f(agg,'probe:gain_moderate')} | {f(agg,'probe:cross_moderate','{:.2f}')} | {f(agg,'probe_t04:gain_moderate')} | "
                          f"{f(agg,'inv:gain_moderate')} | {f(agg,'inv:cross_moderate','{:.2f}')} | {f(agg,'top1_train','{:.2f}')} | "
                          f"{f(agg,'ret_train','{:.0f}')} | {f(agg,'ret_moderate','{:.0f}')} | {f(agg,'cv_r2_zs')} |")
            md.append(params_line(per_arm))
            diffkeys = [('probe:gain_moderate', 'probe frac mod'), ('probe_t04:gain_moderate', 'probe t0-4 frac mod'), ('inv:gain_moderate', 'inversion frac mod'), ('succ_moderate', 'success moderate')]
        # ---- statsC vs control contrast (seed-level, Welch) ----------------------------------------
        if 'control_pdt' in per_arm and 'statsC' in per_arm:
            md.append('\nstatsC minus control (seed means; Welch t over seeds; |t| < 2 read as not separated):\n')
            md.append('| metric | control | statsC | diff | Welch t |'); md.append('|---|---|---|---|---|')
            contrast = {}
            for k, label in [('id_attain', 'ID attainment'), ('cv_r2', 'probe CV R\u00b2')] + diffkeys:
                c, t = per_arm['control_pdt'].get(k), per_arm['statsC'].get(k)
                if not c or not t or c[2] == 0 or t[2] == 0:
                    continue
                se = np.sqrt((c[1] ** 2) / max(c[2] - 1, 1) + (t[1] ** 2) / max(t[2] - 1, 1)) if (c[2] > 1 and t[2] > 1) else float('nan')
                tw = (t[0] - c[0]) / se if se and np.isfinite(se) and se > 0 else float('nan')
                contrast[k] = {'control': c[0], 'statsC': t[0], 'diff': t[0] - c[0], 'welch_t': tw, 'n': [c[2], t[2]]}
                md.append(f'| {label} | {c[0]:+.3f} (n={c[2]}) | {t[0]:+.3f} (n={t[2]}) | {t[0]-c[0]:+.3f} | {tw:+.2f} |')
            summary[fam]['contrast'] = contrast
            sc = per_arm['statsC']
            verdict = []
            id_ok = bool('id_attain' in sc and sc['id_attain'][2] and sc['id_attain'][0] >= GATE_ID)
            pr_ok = bool('cv_r2' in sc and sc['cv_r2'][2] and sc['cv_r2'][0] >= GATE_PROBE)
            if 'id_attain' in sc and sc['id_attain'][2]:
                verdict.append(f"ID gate {'pass' if id_ok else 'FAIL'} ({sc['id_attain'][0]:.3f})")
            if 'cv_r2' in sc and sc['cv_r2'][2]:
                verdict.append(f"probe gate {'pass' if pr_ok else 'FAIL'} ({sc['cv_r2'][0]:.3f})")
            gk = diffkeys[0][0]
            better = False
            if gk in contrast:
                ct = contrast[gk]
                better = bool(np.isfinite(ct['welch_t']) and ct['welch_t'] >= 2)
                if better:
                    sep = 'statsC BETTER than control, t >= 2'
                elif np.isfinite(ct['welch_t']) and ct['welch_t'] <= -2:
                    sep = 'statsC worse than control (more snapped), t <= -2'
                else:
                    sep = 'not separated from control, |t| < 2'
                verdict.append(f"beyond-hull {diffkeys[0][1]} statsC {ct['statsC']:+.3f} vs control {ct['control']:+.3f} ({sep}, t={ct['welch_t']:+.2f})")
            # pre-registered prediction: statsC fails ID or probe gate, or (both pass and) is not better beyond the hull
            counterexample = id_ok and pr_ok and better
            verdict.append('pre-registered prediction ' + ('VIOLATED: counterexample (both gates pass and statsC recovers more beyond the hull)'
                                                          if counterexample else 'HOLDS (statsC is an invalid intervention here)'))
            summary[fam]['counterexample'] = counterexample
            summary[fam]['verdict'] = '; '.join(verdict)
            md.append(f'\nverdict: {summary[fam]["verdict"]}')
    with open(os.path.join(a.out, 't3_long.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=['family', 'arm', 'seed', 'metric', 'value']); w.writeheader(); w.writerows(long_rows)
    json.dump(summary, open(os.path.join(a.out, 't3_summary.json'), 'w'), indent=1)
    hdr = ['# T3: statsC negative control on the five excluded families', '', __doc__, 'Arms:'] + [f'- `{k}`: {d}' for k, _, _, _, d in ARMS]
    open(os.path.join(a.out, 't3_summary.md'), 'w').write('\n'.join(hdr + md) + '\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main()

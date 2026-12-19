# ORACLE-z decomposition: does the OOD failure of a context_z arm come from
# INFERENCE (the code z snaps to the training hull) or from EXECUTION (the
# policy cannot realize an out-of-hull task even when handed the right code)?
#
# The fix arms make this directly testable: z is
# an explicit, prompt-only input, so it can be OVERRIDDEN at rollout time.
# Three conditions, otherwise the EXACT few-shot protocol of eval_rollout.py
# (same FamilyData.eval_prompt, same hullsnap.rollout.evaluate_episode_rtg,
# same rtg target, raw per-timestep logging):
#
#   inferred      z = encode_prompt(eval prompt of the task itself). This is the
#                 arm's own normal eval path (z=None -> the model encodes), so
#                 it reproduces the arm's headline numbers.
#   oracle        z = the value the encoder WOULD produce for the true theta.
#                   * arm C ('stats'): EXACT and principled. The encoder is
#                     z = affine(phi) with phi = the family sufficient statistic
#                     (cheetah-vel: mean achieved forward velocity of the prompt
#                     steps), whose population value for the true task IS theta.
#                     So z_oracle(theta) = affine(theta), using the checkpoint's
#                     OWN registered affine weights + de-normalization buffers.
#                     No constant is re-derived by hand.
#                   * arm B ('gru'): APPROXIMATE. There is no closed form, so we
#                     fit the encoder's own train-task map theta -> z_inferred
#                     (OLS, 20 train tasks) and linearly extrapolate it to OOD
#                     theta. Secondary to arm C; the fit quality (per-dim R^2,
#                     train residual norm) is logged in the sidecar and must be
#                     quoted with the result.
#   nearest_hull  z = oracle z of the NEAREST IN-HULL theta (clip to the hull
#                 interval; identity for in-hull tasks). This emulates a PERFECT
#                 snap, so (oracle - nearest_hull) is exactly what correct task
#                 knowledge buys, and (expert - oracle) is what execution still
#                 cannot deliver.
#
# Per-timestep raw states are logged so the achieved-velocity readout (obs
# index 8 for cheetah-vel, steady window t >= 100, same convention as
# invert_actions.py) can be computed per condition.
#
# Run with MuJoCo 2.1 and mujoco-py set up:
#   export LD_LIBRARY_PATH=$HOME/.mujoco/mujoco210/bin:/usr/lib/nvidia \
#          MUJOCO_PY_MUJOCO_PATH=$HOME/.mujoco/mujoco210
#   python scripts/oracle_z_eval.py \
#       --ckpt .../statsC_seed0/model_final.pt --family cheetah-vel-custom \
#       --episodes 5 --device cuda
import sys

import argparse
import json
import os
import random
import time

import numpy as np
import torch

HULLSNAP_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if HULLSNAP_ROOT not in sys.path:
    sys.path.insert(0, HULLSNAP_ROOT)

from hullsnap.dt_common import (  # noqa: E402
    hull_interval_from_manifest, load_dt_checkpoint, load_family,
    subsample_tasks, thetas_from_manifest)
from hullsnap.rollout import evaluate_episode_rtg  # noqa: E402

CONDITIONS = ('inferred', 'oracle', 'nearest_hull')

# achieved-velocity readout per family (obs index, steady-state start step);
# same convention as scripts/invert_actions.py (vel_obs_index / steady_t).
VEL_OBS_INDEX = {'cheetah-vel-custom': 8}


class ZOverrideModel:
    """Thin proxy that forces a fixed code z into every UnifiedDT.get_action
    call. evaluate_episode_rtg only ever touches .eval() and .get_action(), and
    UnifiedDT.forward uses an explicitly passed z INSTEAD of encode_prompt(),
    so the rollout is the untouched eval code path with one substituted input
    (the prompt tokens are still passed, keeping sequence geometry identical -
    they are attention-masked out in context_z mode anyway)."""

    def __init__(self, model, z):
        self.model = model
        self.z = z

    def eval(self):
        self.model.eval()
        return self

    def get_action(self, *args, **kwargs):
        kwargs['z'] = self.z
        return self.model.get_action(*args, **kwargs)


def stats_phi(enc, prompt):
    """phi(prompt) of ContextEncoderStats, recomputed outside the module so the
    affine head can be fed a HAND-SET phi (the oracle). Mirrors
    hullsnap/models/unified_dt.py:ContextEncoderStats.forward line for line;
    main() asserts affine(stats_phi(prompt)) == encode_prompt(prompt) on every
    task, so the duplication cannot silently drift."""
    prompt_states, _pa, prompt_rewards, _pd, _prtg, _pt, prompt_mask = prompt
    raw = prompt_states[..., list(enc.obs_dims)] * enc.sel_std + enc.sel_mean
    m = prompt_mask.to(raw.dtype)
    if enc.kind == 'mean_obs':
        w = m / m.sum(dim=1, keepdim=True).clamp(min=1.0)
    elif enc.kind == 'reward_weighted_obs':
        logits = prompt_rewards.squeeze(-1) / enc.tau
        logits = logits.masked_fill(m <= 0, -1e9)
        w = torch.softmax(logits, dim=1)
    else:
        raise ValueError(f'unknown stats kind {enc.kind!r}')
    return (w.unsqueeze(-1) * raw).sum(dim=1)


class OracleZ:
    """theta -> the code z the encoder would produce for that true task."""

    def __init__(self, model, kind, device, theta_dim):
        self.kind = kind
        self.device = device
        self.model = model
        self.info = {'construction': kind}
        if kind == 'stats':
            enc = model.context_encoder
            n_phi = len(enc.obs_dims)
            if n_phi != theta_dim:
                raise ValueError(
                    f'stats encoder expects {n_phi}-dim phi but theta is '
                    f'{theta_dim}-dim; the "phi = theta" oracle identity only '
                    f'holds when the sufficient statistic IS the task parameter')
            self.info['exact'] = True
            self.info['note'] = ('z = affine(phi) with phi set to the true '
                                 'theta; ckpt affine weights + registered '
                                 'de-normalization buffers, nothing re-derived')
        elif kind == 'gru':
            self.info['exact'] = False
            self.info['note'] = ('APPROXIMATION: OLS fit of the encoder own '
                                 'train-task map theta -> z_inferred, linearly '
                                 'extrapolated to OOD theta')
        else:
            raise ValueError(f'unsupported context encoder {kind!r}')

    def fit(self, thetas_train, z_train):
        """arm B only: OLS z ~ [theta, 1] on the train tasks."""
        assert self.kind == 'gru'
        X = np.concatenate([np.asarray(thetas_train, dtype=np.float64),
                            np.ones((len(thetas_train), 1))], axis=1)
        Z = np.asarray(z_train, dtype=np.float64)
        coef, *_ = np.linalg.lstsq(X, Z, rcond=None)
        self.coef = coef                       # (theta_dim + 1, z_dim)
        resid = Z - X @ coef
        ss_res = (resid ** 2).sum(axis=0)
        ss_tot = ((Z - Z.mean(axis=0)) ** 2).sum(axis=0)
        with np.errstate(invalid='ignore', divide='ignore'):
            r2 = 1.0 - ss_res / ss_tot
        self.info.update({
            'fit_n_train_tasks': int(len(thetas_train)),
            'fit_r2_per_dim': [float(v) for v in r2],
            'fit_r2_min': float(np.nanmin(r2)),
            'fit_r2_mean': float(np.nanmean(r2)),
            'fit_train_resid_norm_mean': float(
                np.linalg.norm(resid, axis=1).mean()),
            'fit_train_z_norm_mean': float(np.linalg.norm(Z, axis=1).mean()),
            'coef': coef.tolist(),
        })

    def __call__(self, theta):
        th = np.asarray(theta, dtype=np.float32).reshape(1, -1)
        if self.kind == 'stats':
            with torch.no_grad():
                phi = torch.from_numpy(th).to(self.device)
                return self.model.context_encoder.affine(phi)
        x = np.concatenate([th.astype(np.float64), np.ones((1, 1))], axis=1)
        z = x @ self.coef
        return torch.from_numpy(z.astype(np.float32)).to(self.device)


def resolve_tasks(args, splits):
    wanted = [s.strip() for s in args.splits.split(',') if s.strip()]
    for s in wanted:
        if s not in splits:
            raise ValueError(f'unknown split {s!r}, have {sorted(splits)}')
    if args.tasks:
        tids = [int(x) for x in args.tasks.split(',')]
        out = {s: [t for t in tids if t in splits[s]] for s in wanted}
        missing = set(tids) - {t for v in out.values() for t in v}
        if missing:
            raise ValueError(f'tasks {sorted(missing)} not in splits {wanted}')
        return {s: v for s, v in out.items() if v}
    return {s: subsample_tasks(splits[s], args.tasks_per_split) for s in wanted}


def main(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)

    data, manifest = load_family(args.data_dir, args.family, K=1, prompt_length=1,
                                 rtg_scale=args.rtg_scale)
    model, ckpt_args, it = load_dt_checkpoint(
        args.ckpt, data.obs_dim, data.act_dim, data.max_ep_len, device=args.device)
    if ckpt_args.get('mode') != 'context_z':
        raise SystemExit(f'{args.ckpt} is mode {ckpt_args.get("mode")!r}; the '
                         f'oracle-z decomposition needs a context_z arm')
    if ckpt_args.get('family') not in (None, args.family):
        print(f'WARNING: ckpt trained on {ckpt_args.get("family")!r}, '
              f'rolling out on {args.family!r}')
    data.K = int(ckpt_args['K'])
    data.prompt_length = int(ckpt_args['prompt_length'])
    enc_kind = ckpt_args.get('context_encoder', 'gru')
    print(f'loaded {args.ckpt} (iter {it}); encoder={enc_kind} '
          f'z_dim={ckpt_args.get("z_dim")} K={data.K} '
          f'prompt_length={data.prompt_length} rtg_scale={data.rtg_scale}')

    thetas = thetas_from_manifest(manifest)
    hull = hull_interval_from_manifest(manifest)
    if hull is None:
        raise SystemExit('nearest-hull condition needs a 1-D interval hull in '
                         'manifest["hull"]')
    hull_lo, hull_hi = hull
    print(f'hull interval [{hull_lo}, {hull_hi}]')

    eval_task_ids = resolve_tasks(args, data.splits)
    all_tids = sorted({t for v in eval_task_ids.values() for t in v})
    data.load_prompt_bank(all_tids)
    split_of = {t: s for s, v in eval_task_ids.items() for t in v}

    conditions = [c.strip() for c in args.conditions.split(',') if c.strip()]
    for c in conditions:
        if c not in CONDITIONS:
            raise ValueError(f'unknown condition {c!r}, have {CONDITIONS}')

    # ---- codes ------------------------------------------------------------
    prompts, z_inferred, phi_inferred = {}, {}, {}
    for tid in all_tids:
        prompt = data.eval_prompt(tid, device)
        prompts[tid] = prompt
        with torch.no_grad():
            z = model.encode_prompt(prompt)
        assert z is not None and torch.isfinite(z).all(), f'bad z, task {tid}'
        z_inferred[tid] = z
        if enc_kind == 'stats':
            with torch.no_grad():
                phi = stats_phi(model.context_encoder, prompt)
                z_chk = model.context_encoder.affine(phi)
            # the recomputed phi must reproduce the module exactly, otherwise
            # the oracle (which feeds a hand-set phi into the same affine) would
            # be measuring a different encoder than the one being evaluated
            assert torch.allclose(z_chk, z, atol=0, rtol=0), \
                f'stats_phi drift on task {tid}'
            phi_inferred[tid] = phi.cpu().numpy().ravel()

    oracle = OracleZ(model, enc_kind, device, thetas.shape[1])
    if enc_kind == 'gru':
        train_tids = [t for t in all_tids if split_of[t] == 'train']
        if len(train_tids) < thetas.shape[1] + 2:
            raise SystemExit('arm B oracle needs the train split in --splits')
        oracle.fit([thetas[t] for t in train_tids],
                   [z_inferred[t].cpu().numpy().ravel() for t in train_tids])
        print(f'arm B oracle fit: R^2 per dim '
              f'{np.round(oracle.info["fit_r2_per_dim"], 4).tolist()}, '
              f'train residual norm {oracle.info["fit_train_resid_norm_mean"]:.4f} '
              f'(|z| {oracle.info["fit_train_z_norm_mean"]:.4f})')

    z_used, theta_used = {}, {}
    for tid in all_tids:
        th = thetas[tid]
        th_nh = np.clip(th, hull_lo, hull_hi)
        for cond in conditions:
            if cond == 'inferred':
                z_used[(cond, tid)] = None          # model encodes it itself
                theta_used[(cond, tid)] = None
            elif cond == 'oracle':
                z_used[(cond, tid)] = oracle(th)
                theta_used[(cond, tid)] = th
            else:
                z_used[(cond, tid)] = oracle(th_nh)
                theta_used[(cond, tid)] = th_nh

    # ---- rollouts ---------------------------------------------------------
    from hullsnap.envs import make_env

    vel_idx = VEL_OBS_INDEX.get(args.family) if args.vel_obs_index is None \
        else int(args.vel_obs_index)
    rows = {k: [] for k in ('condition', 'task_id', 'split', 'episode', 't',
                            'states', 'actions', 'rewards')}
    ep_rows = {k: [] for k in ('condition', 'task_id', 'split', 'episode',
                               'return', 'length', 'rtg_target')}
    summary = []
    start = time.time()
    for cond in conditions:
        for tid in all_tids:
            split = split_of[tid]
            env = make_env(args.family, tid)
            env.seed(args.seed * 1000 + tid)
            assert env.observation_space.shape[0] == data.obs_dim
            zov = z_used[(cond, tid)]
            roll_model = model if zov is None else ZOverrideModel(model, zov)
            target = data.rtg_target_for(tid, args.rtg_target)
            rets, vels, vels_steady = [], [], []
            for ep in range(args.episodes):
                ret, length, traj = evaluate_episode_rtg(
                    env, data.obs_dim, data.act_dim, roll_model,
                    max_ep_len=data.max_ep_len, scale=data.rtg_scale,
                    state_mean=data.state_mean, state_std=data.state_std,
                    device=device, target_return=target, prompt=prompts[tid],
                    collect=True)
                for key, arr in (('states', traj['states']),
                                 ('actions', traj['actions']),
                                 ('rewards', traj['rewards'])):
                    assert np.isfinite(arr).all(), f'non-finite {key}, task {tid}'
                    rows[key].append(arr)
                rows['condition'].append(np.full(length, cond, dtype='<U16'))
                rows['task_id'].append(np.full(length, tid, dtype=np.int32))
                rows['split'].append(np.full(length, split, dtype='<U16'))
                rows['episode'].append(np.full(length, ep, dtype=np.int32))
                rows['t'].append(np.arange(length, dtype=np.int32))
                ep_rows['condition'].append(cond)
                ep_rows['task_id'].append(tid)
                ep_rows['split'].append(split)
                ep_rows['episode'].append(ep)
                ep_rows['return'].append(float(ret))
                ep_rows['length'].append(int(length))
                ep_rows['rtg_target'].append(float(target))
                rets.append(float(ret))
                if vel_idx is not None:
                    # states are RAW (un-normalized) env observations
                    v = traj['states'][:, vel_idx]
                    vels.append(float(v.mean()))
                    vs = v[np.arange(length) >= args.steady_t]
                    vels_steady.append(float(vs.mean()) if len(vs) else np.nan)
            zu = z_used[(cond, tid)]
            zu = (z_inferred[tid] if zu is None else zu).detach().cpu().numpy().ravel()
            summary.append({
                'condition': cond,
                'task_id': int(tid),
                'split': split,
                'theta': float(thetas[tid][0]) if thetas.shape[1] == 1 else
                         [float(v) for v in thetas[tid]],
                'theta_z': (None if theta_used[(cond, tid)] is None else
                            float(np.ravel(theta_used[(cond, tid)])[0])),
                'return_mean': float(np.mean(rets)),
                'return_std': float(np.std(rets)),
                'achieved_vel_mean': float(np.mean(vels)) if vels else None,
                'achieved_vel_steady_mean': (float(np.nanmean(vels_steady))
                                             if vels_steady else None),
                'z': [float(v) for v in zu],
                'phi_inferred': (None if tid not in phi_inferred else
                                 [float(v) for v in phi_inferred[tid]]),
            })
            msg = (f'[{cond}/{split}] task {tid} (theta '
                   f'{float(thetas[tid][0]):.2f}): return '
                   f'{np.mean(rets):.1f}')
            if vels_steady:
                msg += f', v_steady {np.nanmean(vels_steady):.3f}'
            print(f'{msg} ({time.time() - start:.0f}s)', flush=True)

    # ---- write ------------------------------------------------------------
    run_name = args.run_name or (
        f'{os.path.basename(os.path.dirname(os.path.abspath(args.ckpt)))}'
        f'_iter{it}')
    out_dir = os.path.join(args.out_root, args.family, f'oracle_z_{run_name}')
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.join(out_dir, 'oracle_z')
    np.savez_compressed(
        stem + '_rollouts.npz',
        condition=np.concatenate(rows['condition']),
        task_id=np.concatenate(rows['task_id']),
        split=np.concatenate(rows['split']),
        episode=np.concatenate(rows['episode']),
        t=np.concatenate(rows['t']),
        states=np.concatenate(rows['states'], axis=0),
        actions=np.concatenate(rows['actions'], axis=0),
        rewards=np.concatenate(rows['rewards']),
        ep_condition=np.asarray(ep_rows['condition'], dtype='<U16'),
        ep_task_id=np.asarray(ep_rows['task_id'], dtype=np.int32),
        ep_split=np.asarray(ep_rows['split'], dtype='<U16'),
        ep_episode=np.asarray(ep_rows['episode'], dtype=np.int32),
        ep_return=np.asarray(ep_rows['return'], dtype=np.float64),
        ep_length=np.asarray(ep_rows['length'], dtype=np.int32),
        ep_rtg_target=np.asarray(ep_rows['rtg_target'], dtype=np.float64),
        theta=thetas,
    )
    sidecar = {
        'family': args.family,
        'ckpt': os.path.abspath(args.ckpt),
        'ckpt_iter': it,
        'run_name': run_name,
        'context_encoder': enc_kind,
        'z_dim': int(ckpt_args.get('z_dim', 0)),
        'train_seed': ckpt_args.get('seed'),
        'conditions': conditions,
        'hull_interval': [hull_lo, hull_hi],
        'seed': args.seed,
        'episodes': args.episodes,
        'eval_task_ids': eval_task_ids,
        'rtg_scale': data.rtg_scale,
        'rtg_target_cli': args.rtg_target,
        'vel_obs_index': vel_idx,
        'steady_t': args.steady_t,
        'oracle': oracle.info,
        'expert_return': {str(t): data.rtg_target_for(t, None) for t in all_tids},
        'per_task': summary,
        'wall_time_s': time.time() - start,
    }
    with open(stem + '_summary.json', 'w') as f:
        json.dump(sidecar, f, indent=2)
    with open(stem + '_summary.csv', 'w') as f:
        cols = ['condition', 'task_id', 'split', 'theta', 'theta_z',
                'return_mean', 'return_std', 'achieved_vel_mean',
                'achieved_vel_steady_mean']
        f.write(','.join(cols) + '\n')
        for r in summary:
            f.write(','.join('' if r[c] is None else str(r[c]) for c in cols) + '\n')
    print(f'wrote {stem}_rollouts.npz + _summary.json/.csv '
          f'({len(ep_rows["task_id"])} episodes, '
          f'{time.time() - start:.0f}s)')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--ckpt', type=str, required=True)
    p.add_argument('--family', type=str, default='cheetah-vel-custom',
                   choices=['cheetah-vel-custom', 'ant-goal-custom',
                            'mw-reach', 'mw-push',
                            'ant-dir-custom', 'walker-mass', 'hopper-mass'])
    p.add_argument('--data_dir', type=str,
                   default=os.environ.get('HULLSNAP_DATASETS', 'data'))
    p.add_argument('--out_root', type=str,
                   default=os.environ.get('HULLSNAP_RESULTS', 'results'))
    p.add_argument('--run_name', type=str, default=None)
    p.add_argument('--conditions', type=str,
                   default='inferred,oracle,nearest_hull')
    p.add_argument('--splits', type=str, default='train,moderate,extreme')
    p.add_argument('--tasks', type=str, default=None)
    p.add_argument('--tasks_per_split', type=int, default=0,
                   help='evenly-spaced subsample per split; 0 = all')
    p.add_argument('--episodes', type=int, default=5)
    p.add_argument('--steady_t', type=int, default=100)
    p.add_argument('--vel_obs_index', type=int, default=None)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--device', type=str, default='cpu')
    p.add_argument('--rtg_target', type=float, default=None)
    p.add_argument('--rtg_scale', type=float, default=None)
    main(p.parse_args())

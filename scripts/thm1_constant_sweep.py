# Theorem 1 constants, measured (T4).
#
# Theorem 1 (Section 8, Appendix A) needs, from the data,
#   c          return sharpness (Assumption 4):
#              J*(theta) - J_theta(pi_theta') >= c |theta - theta'|
#              for theta' near the hull,
#   delta_out  the out-of-hull slack of the agent's estimate (Assumption 2),
#   rho        its proportional form delta_out <= rho d(theta).
# c is a property of the pair (family, learned conditioning map theta' ->
# pi_theta'), so it has to be measured on a model whose conditioning map can
# be driven to an ARBITRARY theta'. The statsC arm (context_z, 'stats'
# encoder) is that model: its code is z = affine(phi) with phi the prompt's
# mean forward velocity, whose population value is theta, so feeding
# phi := theta' through the checkpoint's own affine head is the exact code
# the encoder would produce for a prompt from task theta'
# (a verified identity).
#
# This script measures the full matrix
#     J(theta, theta') = return in env task theta under code z(theta'),
# theta over all 40 tasks x theta' over the 40 task velocities (0.1..4.0,
# step 0.1; the grid IS the manifest theta list so the diagonal
# J(theta, theta) is exact), 5 episodes x 200 steps each, with the few_shot
# eval prompt and per-task RTG of eval_rollout.py / oracle_z_eval.py. The code
# override is the ZOverrideModel proxy of scripts/oracle_z_eval.py, imported
# unchanged; no shared rollout code is touched.
#
# Common random numbers: the env is re-seeded with seed*1000 + tid before
# EVERY code's block of episodes, so all theta' for a given theta face the
# same reset sequence and L(theta, theta') = J(theta, theta) - J(theta, theta')
# is a paired difference (the policy itself is deterministic in eval).
#
# Layout (one directory per checkpoint seed, sharded over env tasks so a
# seed can run as several CPU processes):
#     <out_dir>/shard<i>_episodes.csv   per-episode rows
#     <out_dir>/shard<i>_meta.json      validation + timing of the shard
#     <out_dir>/J_grid.csv              (--merge) one row per (task, code)
#     <out_dir>/J_grid_summary.json     (--merge) sidecar
# Constants and figures are computed from J_grid.csv by
# scripts/thm1_constant_analysis.py.
#
# Run (MuJoCo 2.1 and mujoco-py set up, CPU only; batch-1 rollouts gain nothing from
# a GPU):
#   export LD_LIBRARY_PATH=$HOME/.mujoco/mujoco210/bin:/usr/lib/nvidia \
#          MUJOCO_PY_MUJOCO_PATH=$HOME/.mujoco/mujoco210 OMP_NUM_THREADS=2
#   python scripts/thm1_constant_sweep.py \
#       --ckpt .../statsC_seed0/model_final.pt --out_dir .../thm1_sweep/seed0 \
#       --shard 0 --n_shards 4
#   python scripts/thm1_constant_sweep.py \
#       --merge --out_dir .../thm1_sweep/seed0
import sys

import argparse
import glob
import json
import os
import random
import time

import numpy as np
import torch

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
HULLSNAP_ROOT = os.path.dirname(SCRIPTS_DIR)
for p in (HULLSNAP_ROOT, SCRIPTS_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from oracle_z_eval import OracleZ, ZOverrideModel, stats_phi  # noqa: E402

from hullsnap.dt_common import (  # noqa: E402
    hull_interval_from_manifest, load_dt_checkpoint, load_family,
    thetas_from_manifest)
from hullsnap.rollout import evaluate_episode_rtg  # noqa: E402

VEL_OBS_INDEX = {'cheetah-vel-custom': 8}
EPISODE_COLS = ['task_id', 'split', 'theta', 'code_idx', 'theta_code', 'episode',
           'return', 'length', 'rtg_target', 'vel_mean', 'vel_steady']


def parse_float_list(s):
    return [float(v) for v in s.split(',') if v.strip()]


def nearest_index(grid, value):
    i = int(np.argmin(np.abs(np.asarray(grid) - value)))
    if abs(grid[i] - value) > 1e-6:
        raise ValueError(f'{value} is not on the theta grid (nearest {grid[i]})')
    return i


def resolve_code_indices(args, thetas1d):
    n = len(thetas1d)
    if args.code_thetas:
        return [nearest_index(thetas1d, v) for v in parse_float_list(args.code_thetas)]
    step = int(round(args.code_step / 0.1))
    if step < 1 or abs(step * 0.1 - args.code_step) > 1e-9:
        raise ValueError('--code_step must be a multiple of 0.1')
    return list(range(0, n, step))


def resolve_env_tasks(args, n_tasks):
    if args.env_tasks:
        tids = [int(v) for v in args.env_tasks.split(',') if v.strip()]
    else:
        tids = list(range(n_tasks))
    if args.n_shards > 1:
        tids = tids[args.shard::args.n_shards]
    return tids


def run(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)

    data, manifest = load_family(args.data_dir, args.family, K=1, prompt_length=1,
                                 rtg_scale=args.rtg_scale)
    model, ckpt_args, it = load_dt_checkpoint(
        args.ckpt, data.obs_dim, data.act_dim, data.max_ep_len, device=args.device)
    if ckpt_args.get('mode') != 'context_z':
        raise SystemExit(f'{args.ckpt} is mode {ckpt_args.get("mode")!r}; the '
                         f'theta-prime sweep needs a context_z arm')
    enc_kind = ckpt_args.get('context_encoder', 'gru')
    if enc_kind != 'stats':
        raise SystemExit(f'encoder {enc_kind!r}: only the stats arm has an exact '
                         f'oracle code for arbitrary theta-prime')
    data.K = int(ckpt_args['K'])
    data.prompt_length = int(ckpt_args['prompt_length'])
    print(f'loaded {args.ckpt} (iter {it}); encoder={enc_kind} '
          f'z_dim={ckpt_args.get("z_dim")} K={data.K} '
          f'prompt_length={data.prompt_length} rtg_scale={data.rtg_scale}',
          flush=True)

    thetas = thetas_from_manifest(manifest)
    if thetas.shape[1] != 1:
        raise SystemExit('1-D theta family only')
    thetas1d = thetas[:, 0].tolist()
    hull = hull_interval_from_manifest(manifest)
    split_of = {int(t): s for s, v in manifest['task_modes'].items() for t in v}

    code_idx = resolve_code_indices(args, thetas1d)
    env_tids = resolve_env_tasks(args, len(thetas1d))
    print(f'env tasks {env_tids}', flush=True)
    print(f'code grid ({len(code_idx)}): '
          f'{np.round([thetas1d[i] for i in code_idx], 2).tolist()}', flush=True)

    # ---- prompts + oracle codes, with the identity check of oracle_z_eval --
    data.load_prompt_bank(env_tids)
    oracle = OracleZ(model, enc_kind, device, thetas.shape[1])
    prompts, identity_max_abs, phi_err = {}, 0.0, {}
    for tid in env_tids:
        prompt = data.eval_prompt(tid, device)
        prompts[tid] = prompt
        with torch.no_grad():
            z = model.encode_prompt(prompt)
            phi = stats_phi(model.context_encoder, prompt)
            z_chk = model.context_encoder.affine(phi)
        assert z is not None and torch.isfinite(z).all(), f'bad z, task {tid}'
        # the hand-fed-phi path must reproduce the module exactly; otherwise the
        # oracle code of theta' would come from a different encoder
        assert torch.allclose(z_chk, z, atol=0, rtol=0), f'stats_phi drift, task {tid}'
        identity_max_abs = max(identity_max_abs, float((z_chk - z).abs().max()))
        phi_err[tid] = float(phi.item() - thetas1d[tid])
    codes = {ci: oracle(np.array([thetas1d[ci]])) for ci in code_idx}
    for ci in code_idx:
        assert torch.isfinite(codes[ci]).all()
        # the diagonal code is literally the oracle of the task's own theta
        assert torch.equal(codes[ci], oracle(thetas[ci])), 'diagonal code mismatch'

    # ---- rollouts ---------------------------------------------------------
    from hullsnap.envs import make_env
    vel_idx = VEL_OBS_INDEX.get(args.family)
    os.makedirs(args.out_dir, exist_ok=True)
    stem = os.path.join(args.out_dir, f'shard{args.shard}')
    rows = []
    start = time.time()
    n_ep_total = len(env_tids) * len(code_idx) * args.episodes
    done = 0
    for tid in env_tids:
        env = make_env(args.family, tid)
        assert env.observation_space.shape[0] == data.obs_dim
        target = data.rtg_target_for(tid, args.rtg_target)
        for ci in code_idx:
            # common random numbers across codes: same reset sequence per task
            env.seed(args.seed * 1000 + tid)
            roll_model = ZOverrideModel(model, codes[ci])
            for ep in range(args.episodes):
                ret, length, traj = evaluate_episode_rtg(
                    env, data.obs_dim, data.act_dim, roll_model,
                    max_ep_len=data.max_ep_len, scale=data.rtg_scale,
                    state_mean=data.state_mean, state_std=data.state_std,
                    device=device, target_return=target, prompt=prompts[tid],
                    collect=True)
                assert np.isfinite(traj['rewards']).all(), f'non-finite reward {tid}'
                v = traj['states'][:, vel_idx] if vel_idx is not None else None
                vs = (v[np.arange(length) >= args.steady_t]
                      if v is not None else np.array([]))
                rows.append({
                    'task_id': int(tid), 'split': split_of[tid],
                    'theta': float(thetas1d[tid]),
                    'code_idx': int(ci), 'theta_code': float(thetas1d[ci]),
                    'episode': int(ep), 'return': float(ret), 'length': int(length),
                    'rtg_target': float(target),
                    'vel_mean': float(v.mean()) if v is not None else float('nan'),
                    'vel_steady': float(vs.mean()) if len(vs) else float('nan'),
                })
                done += 1
            el = time.time() - start
            rets = [r['return'] for r in rows[-args.episodes:]]
            print(f'[task {tid} theta {thetas1d[tid]:.2f} | code {thetas1d[ci]:.2f}] '
                  f'return {np.mean(rets):8.2f}  ({done}/{n_ep_total} ep, '
                  f'{el:.0f}s, {el / done:.2f} s/ep)', flush=True)
        # flush after every env task so a killed shard keeps its finished tasks
        write_episode_csv(stem + '_episodes.csv', rows)

    write_episode_csv(stem + '_episodes.csv', rows)
    meta = {
        'family': args.family, 'ckpt': os.path.abspath(args.ckpt), 'ckpt_iter': it,
        'train_seed': ckpt_args.get('seed'), 'seed': args.seed,
        'episodes': args.episodes, 'steady_t': args.steady_t,
        'rtg_scale': data.rtg_scale, 'rtg_target_cli': args.rtg_target,
        'hull_interval': hull, 'env_tasks': env_tids,
        'code_idx': code_idx, 'theta_code': [thetas1d[i] for i in code_idx],
        'shard': args.shard, 'n_shards': args.n_shards,
        'oracle': oracle.info,
        'identity_check': {'passed': True, 'max_abs_diff': identity_max_abs,
                           'note': 'affine(stats_phi(prompt)) == encode_prompt(prompt), '
                                   'atol=rtol=0, every env task of this shard'},
        'phi_minus_theta_inferred': phi_err,
        'n_episodes': len(rows), 'wall_time_s': time.time() - start,
        'threads': args.threads,
    }
    with open(stem + '_meta.json', 'w') as f:
        json.dump(meta, f, indent=2)
    print(f'wrote {stem}_episodes.csv ({len(rows)} episodes, '
          f'{time.time() - start:.0f}s)', flush=True)


def write_episode_csv(path, rows):
    tmp = path + '.tmp'
    with open(tmp, 'w') as f:
        f.write(','.join(EPISODE_COLS) + '\n')
        for r in rows:
            f.write(','.join(str(r[c]) for c in EPISODE_COLS) + '\n')
    os.replace(tmp, path)


def merge(args):
    import pandas as pd
    files = sorted(glob.glob(os.path.join(args.out_dir, 'shard*_episodes.csv')))
    if not files:
        raise SystemExit(f'no shard csv in {args.out_dir}')
    ep = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    metas = [json.load(open(f)) for f in
             sorted(glob.glob(os.path.join(args.out_dir, 'shard*_meta.json')))]
    g = ep.groupby(['task_id', 'split', 'theta', 'code_idx', 'theta_code'])
    grid = g.agg(return_mean=('return', 'mean'), return_std=('return', 'std'),
                 n_ep=('return', 'size'), vel_mean=('vel_mean', 'mean'),
                 vel_steady_mean=('vel_steady', 'mean'),
                 rtg_target=('rtg_target', 'first')).reset_index()
    grid['return_std'] = grid['return_std'].fillna(0.0)
    grid = grid.sort_values(['task_id', 'code_idx']).reset_index(drop=True)
    grid.to_csv(os.path.join(args.out_dir, 'J_grid.csv'), index=False)

    n_tasks = grid['task_id'].nunique()
    n_codes = grid['code_idx'].nunique()
    complete = len(grid) == n_tasks * n_codes and (grid['n_ep'] == grid['n_ep'].iloc[0]).all()
    diag = grid[np.isclose(grid['theta'], grid['theta_code'])]
    summary = {
        'out_dir': os.path.abspath(args.out_dir),
        'n_shards_found': len(files), 'n_episode_rows': int(len(ep)),
        'n_tasks': int(n_tasks), 'n_codes': int(n_codes),
        'episodes_per_cell': int(grid['n_ep'].iloc[0]), 'complete_grid': bool(complete),
        'identity_check_all_shards': all(m['identity_check']['passed'] for m in metas),
        'identity_max_abs_diff': max(m['identity_check']['max_abs_diff'] for m in metas),
        'phi_minus_theta_inferred_max_abs': max(
            abs(v) for m in metas for v in m['phi_minus_theta_inferred'].values()),
        'wall_time_s_per_shard': [m['wall_time_s'] for m in metas],
        'wall_time_s_max': max(m['wall_time_s'] for m in metas),
        'ckpt': metas[0]['ckpt'], 'train_seed': metas[0]['train_seed'],
        'hull_interval': metas[0]['hull_interval'],
        'diag_return_by_split': {
            s: float(diag.loc[diag['split'] == s, 'return_mean'].mean())
            for s in sorted(diag['split'].unique())} if len(diag) else {},
    }
    with open(os.path.join(args.out_dir, 'J_grid_summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--merge', action='store_true',
                   help='combine shard csvs in --out_dir into J_grid.csv')
    p.add_argument('--ckpt', type=str, default=None)
    p.add_argument('--family', type=str, default='cheetah-vel-custom',
                   choices=['cheetah-vel-custom'])
    p.add_argument('--data_dir', type=str, default=os.environ.get('HULLSNAP_DATASETS', 'data'))
    p.add_argument('--out_dir', type=str, required=True)
    p.add_argument('--code_step', type=float, default=0.1,
                   help='theta-prime grid spacing (multiple of 0.1; 0.1 = all 40)')
    p.add_argument('--code_thetas', type=str, default=None,
                   help='explicit theta-prime list (smoke), e.g. 1.1,2.0,3.0')
    p.add_argument('--env_tasks', type=str, default=None,
                   help='explicit env task ids; default all 40')
    p.add_argument('--shard', type=int, default=0)
    p.add_argument('--n_shards', type=int, default=1)
    p.add_argument('--episodes', type=int, default=5)
    p.add_argument('--steady_t', type=int, default=100)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--device', type=str, default='cpu')
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--rtg_target', type=float, default=None)
    p.add_argument('--rtg_scale', type=float, default=None)
    a = p.parse_args()
    if a.merge:
        merge(a)
    else:
        if a.ckpt is None:
            p.error('--ckpt is required unless --merge')
        run(a)

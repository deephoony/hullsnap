#!/usr/bin/env python3
"""Smoke test of the readout pipeline on a tiny synthetic family (CPU, no MuJoCo, about a minute).

    python tests/smoke_readout.py [--keep DIR]

Writes, in a temporary directory, a synthetic converted dataset with the layout and the task
grid of HalfCheetah-Vel (40 tasks, theta_i = linspace(0.1, 4.0, 40)[i], the train / moderate /
extreme splits of the paper; random 20-D observations whose index 8 carries the task speed,
6-D actions, 60-step trajectories, and for mini-DPT a cache of expert labels so that no expert
policy is needed). It then runs the shipped scripts exactly as in the README:

  1. scripts/train_pdt.py               a one-layer Prompt-DT, 40 iterations
  2. scripts/teacher_forced_readout.py  teacher-forced replay of one reference trajectory under
                                        every task's prompt (the fixed-state readout)
  3. scripts/probe_rollout.py           the ridge probe on that replay, window t in [0, 4]
  4. scripts/train_dpt.py               a one-layer mini-DPT, 40 iterations
  5. scripts/teacher_forced_readout.py  the same replay with --arch dpt
  6. scripts/probe_rollout.py           the probe on the mini-DPT replay

and checks that every step exits 0 and writes its outputs, with a finite cross-validated R^2.
The numbers mean nothing (synthetic data, untrained models); only the plumbing is tested.
"""
import argparse
import csv
import glob
import json
import os
import pickle
import shutil
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FAMILY = 'cheetah-vel-custom'
N_TASKS, OBS, ACT, T = 40, 20, 6, 60
TRAIN = list(range(10, 30))
MODERATE = list(range(5, 10)) + list(range(30, 35))
EXTREME = list(range(0, 5)) + list(range(35, 40))


def make_family(data_dir, seed=0):
    rng = np.random.RandomState(seed)
    fam = os.path.join(data_dir, FAMILY)
    os.makedirs(os.path.join(fam, 'expert_relabel'), exist_ok=True)
    theta = np.linspace(0.1, 4.0, N_TASKS)

    def traj(th, det):
        obs = rng.normal(0.0, 0.3, size=(T, OBS)).astype(np.float32)
        obs[:, 8] = th + rng.normal(0.0, 0.05, size=T)
        obs[:, 18] = 0.0
        act = np.tanh(rng.normal(0.0, 0.5, size=(T, ACT))).astype(np.float32)
        rew = (-np.abs(obs[:, 8] - th) - 0.05 * (act ** 2).sum(1)).astype(np.float32)
        term = np.zeros(T, dtype=bool)
        return {'observations': obs, 'actions': act, 'rewards': rew, 'terminals': term,
                'deterministic': np.array(det)}

    expert = {}
    for t in range(N_TASKS):
        trajs = [traj(theta[t], det) for det in (True, False, False)]
        with open(os.path.join(fam, f'task{t}.pkl'), 'wb') as f:
            pickle.dump(trajs, f)
        with open(os.path.join(fam, f'prompt_task{t}.pkl'), 'wb') as f:
            pickle.dump([traj(theta[t], True), traj(theta[t], True)], f)
        n = sum(len(x['observations']) for x in trajs)
        np.save(os.path.join(fam, 'expert_relabel', f'task{t}_actorstep1000000.npy'),
                np.tanh(rng.normal(size=(n, ACT))).astype(np.float32))
        expert[str(t)] = float(max(x['rewards'].sum() for x in trajs))
    modes = {'train': TRAIN, 'moderate': MODERATE, 'extreme': EXTREME}
    manifest = {'family': FAMILY, 'env_name': FAMILY, 'n_tasks': N_TASKS, 'obs_dim': OBS, 'act_dim': ACT,
                'ep_len': 200, 'd_theta': 1, 'theta_names': ['velocity'],
                'task_modes': modes, 'hull': {'type': 'interval', 'bounds': [1.1, 3.0]},
                'band_boundaries': {'train': [[1.1, 3.0]], 'moderate': [[0.6, 1.0], [3.1, 3.5]],
                                    'extreme': [[0.1, 0.5], [3.6, 4.0]]},
                'theta': [[float(v)] for v in theta]}
    meta = {'family': FAMILY, 'obs_dim': OBS, 'act_dim': ACT, 'ep_len': 200, 'task_modes': modes,
            'state_mean': [0.0] * OBS, 'state_std': [1.0] * OBS, 'rtg_scale': 500.0,
            'rtg_target_per_task': expert, 'rtg_target_train_mean': float(np.mean([expert[str(t)] for t in TRAIN])),
            'per_task': {k: {'expert_return': v} for k, v in expert.items()}}
    for name, obj in (('manifest.json', manifest), ('meta.json', meta)):
        with open(os.path.join(fam, name), 'w') as f:
            json.dump(obj, f, indent=1)
    return fam


def run(step, args, cwd):
    print(f'[smoke] {step}: {" ".join(os.path.relpath(a, ROOT) if a.startswith(ROOT) else a for a in args)}', flush=True)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', MPLBACKEND='Agg', CUDA_VISIBLE_DEVICES='')
    r = subprocess.run([sys.executable] + args, cwd=cwd, env=env, capture_output=True, text=True)
    if r.returncode:
        print(r.stdout[-3000:], r.stderr[-3000:])
        raise SystemExit(f'[smoke] {step} failed (exit {r.returncode})')
    return r.stdout


def probe_cv(csv_path):
    rows = list(csv.DictReader(open(csv_path)))
    vals = [float(r['cv_r2']) for r in rows if r.get('row_type') == 'layer_cv' and r.get('cv_r2') not in ('', None)]
    if not vals or not all(np.isfinite(vals)):
        raise SystemExit(f'[smoke] no finite cv_r2 in {csv_path}')
    return vals


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--keep', default=None, help='keep the synthetic data and outputs in this directory')
    a = ap.parse_args()
    tmp = a.keep or tempfile.mkdtemp(prefix='smoke_readout_')
    os.makedirs(tmp, exist_ok=True)
    data, runs = os.path.join(tmp, 'data'), os.path.join(tmp, 'runs')
    make_family(data)
    S = lambda f: os.path.join(ROOT, 'scripts', f)  # noqa: E731
    small = ['--max_iters', '40', '--warmup_steps', '10', '--batch_size', '8', '--log_interval', '20',
             '--eval_interval', '1000000', '--save_interval', '1000000', '--device', 'cpu', '--n_layer', '1',
             '--embed_dim', '32']
    run('train Prompt-DT', [S('train_pdt.py'), '--family', FAMILY, '--data_dir', data, '--out_dir', runs, '--K', '10'] + small, tmp)
    ck = os.path.join(runs, FAMILY, 'pdt_seed0', 'model_final.pt')
    run('teacher-forced replay (Prompt-DT)', [S('teacher_forced_readout.py'), '--arch', 'pdt', '--ckpt', ck, '--family', FAMILY,
                                              '--data_dir', data, '--out_root', os.path.join(tmp, 'tf'), '--n_prompts', '1',
                                              '--max_steps', '12', '--torch_threads', '1'], tmp)
    npz = glob.glob(os.path.join(tmp, 'tf', FAMILY, 'rollouts_*', 'rollout_few_shot.npz'))
    assert len(npz) == 1, npz
    run('probe, t in [0, 4] (Prompt-DT)', [S('probe_rollout.py'), '--rollout', npz[0], '--family', FAMILY, '--data_dir', data,
                                         '--out_dir', os.path.join(tmp, 'probe'), '--t_window', '0', '4', '--cv_folds', '3'], tmp)
    out = glob.glob(os.path.join(tmp, 'probe', FAMILY, 'probe_rollout_*_t0-4.csv'))
    assert len(out) == 1, out
    cv_pdt = probe_cv(out[0])
    run('train mini-DPT', [S('train_dpt.py'), '--family', FAMILY, '--data_dir', data, '--out_dir', runs,
                           '--context_horizon', '10', '--self_eval_episodes', '0'] + small, tmp)
    ck = os.path.join(runs, FAMILY, 'dpt_seed0', 'model_final.pt')
    assert os.path.exists(ck), ck
    run('teacher-forced replay (mini-DPT)', [S('teacher_forced_readout.py'), '--arch', 'dpt', '--ckpt', ck, '--family', FAMILY,
                                             '--data_dir', data, '--out_root', os.path.join(tmp, 'tf_dpt'), '--n_prompts', '1',
                                             '--max_steps', '12', '--torch_threads', '1'], tmp)
    npz = glob.glob(os.path.join(tmp, 'tf_dpt', FAMILY, 'rollouts_*', 'rollout_few_shot.npz'))
    assert len(npz) == 1, npz
    run('probe, t in [0, 4] (mini-DPT)', [S('probe_rollout.py'), '--rollout', npz[0], '--family', FAMILY, '--data_dir', data,
                                        '--out_dir', os.path.join(tmp, 'probe_dpt'), '--t_window', '0', '4', '--cv_folds', '3'], tmp)
    out = glob.glob(os.path.join(tmp, 'probe_dpt', FAMILY, 'probe_rollout_*_t0-4.csv'))
    assert len(out) == 1, out
    cv_dpt = probe_cv(out[0])
    print(f'[smoke] ok: Prompt-DT probe CV R^2 per layer {[round(v, 3) for v in cv_pdt]}, '
          f'mini-DPT {[round(v, 3) for v in cv_dpt]} (synthetic data; only the plumbing is tested)')
    if not a.keep:
        shutil.rmtree(tmp)


if __name__ == '__main__':
    main()

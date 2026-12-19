# Rollout logger for UnifiedDT checkpoints (Task I).
#
# Loads a train_pdt.py checkpoint, rolls it out on the requested splits/tasks
# of one converted family (env construction via hullsnap.envs.make_env, the
# EXACT eval code path of the trainer: hullsnap.rollout.evaluate_episode_rtg),
# and logs per-timestep (task_id, split, episode, t, s_t, a_t, reward) to one
# compressed npz per invocation under
#   <out_root>/<family>/rollouts_<run_name>/rollout_<prompt_mode>.npz
# (+ a .json sidecar with config and per-task returns).
#
# Prompt modes:
#   few_shot  - fixed best deterministic expert prompt from the prompt bank
#               (FamilyData.eval_prompt, identical to in-training eval)
#   zero_shot - empty prompt (prompt=None; the model runs on its own growing
#               context only)
#
# States are logged RAW (un-normalized), exactly what the env emitted and what
# the SAC expert actors of invert_actions.py consume.
#
# Run with MuJoCo 2.1 and mujoco-py set up:
#   export LD_LIBRARY_PATH=$HOME/.mujoco/mujoco210/bin:/usr/lib/nvidia \
#          MUJOCO_PY_MUJOCO_PATH=$HOME/.mujoco/mujoco210
#   python scripts/eval_rollout.py \
#       --ckpt .../model_final.pt --family cheetah-vel-custom \
#       --prompt_mode few_shot --episodes 2 --tasks_per_split 2 --device cpu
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
    load_dt_checkpoint, load_family, subsample_tasks, thetas_from_manifest)
from hullsnap.rollout import evaluate_episode_rtg  # noqa: E402


def resolve_tasks(args, splits):
    """{split: [task ids]} to roll out, in a deterministic order."""
    wanted_splits = [s.strip() for s in args.splits.split(',') if s.strip()]
    for s in wanted_splits:
        if s not in splits:
            raise ValueError(f'unknown split {s!r}, have {sorted(splits)}')
    if args.tasks:
        tids = [int(x) for x in args.tasks.split(',')]
        out = {s: [t for t in tids if t in splits[s]] for s in wanted_splits}
        missing = set(tids) - {t for v in out.values() for t in v}
        if missing:
            raise ValueError(f'tasks {sorted(missing)} not in splits {wanted_splits}')
        return {s: v for s, v in out.items() if v}
    return {s: subsample_tasks(splits[s], args.tasks_per_split)
            for s in wanted_splits}


def default_run_name(ckpt_path, it):
    run_dir = os.path.basename(os.path.dirname(os.path.abspath(ckpt_path)))
    return f'{run_dir}_iter{it}'


def main(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)

    data, manifest = load_family(args.data_dir, args.family, K=1, prompt_length=1,
                                 rtg_scale=args.rtg_scale)
    model, ckpt_args, it = load_dt_checkpoint(
        args.ckpt, data.obs_dim, data.act_dim, data.max_ep_len, device=args.device)
    if ckpt_args.get('family') not in (None, args.family):
        print(f'WARNING: ckpt was trained on family {ckpt_args.get("family")!r}, '
              f'rolling out on {args.family!r}')
    # batching hyperparameters must match the checkpoint, not the CLI
    data.K = int(ckpt_args['K'])
    data.prompt_length = int(ckpt_args['prompt_length'])
    # D5: the prompt COMPOSITION also comes from the checkpoint;
    # old checkpoints have no key and stay on the trajectory prompt.
    data.prompt_mode = ckpt_args.get('prompt_mode', 'traj')
    print(f'loaded {args.ckpt} (iter {it}); K={data.K} '
          f'prompt_length={data.prompt_length} prompt_mode={data.prompt_mode} '
          f'rtg_scale={data.rtg_scale}')

    eval_task_ids = resolve_tasks(args, data.splits)
    all_tids = [t for v in eval_task_ids.values() for t in v]
    if args.prompt_mode == 'few_shot' and data.prompt_mode == 'traj':
        data.load_prompt_bank(sorted(set(all_tids)))

    from hullsnap.envs import make_env

    rows = {k: [] for k in ('task_id', 'split', 'episode', 't',
                            'states', 'actions', 'rewards')}
    hidden_rows = [] if args.log_hidden else None
    success_rows = [] if args.log_success else None
    # z-probe hook (fix arm): for context_z checkpoints in few_shot
    # mode, log the code z of each task's eval prompt (a pure function of the
    # prompt, constant over the rollout) - npz keys z_task_id/z_split/z + the
    # sidecar's per_task_z. This is the headline z-probe input.
    log_z = (getattr(model, 'mode', '') == 'context_z'
             and args.prompt_mode == 'few_shot')
    z_rows = {'task_id': [], 'split': [], 'z': []} if log_z else None
    ep_rows = {k: [] for k in ('task_id', 'split', 'episode', 'return',
                               'length', 'rtg_target')}
    if args.log_success:
        ep_rows['success'] = []
    per_task_return = {}
    per_task_success = {} if args.log_success else None
    start = time.time()
    for split, tids in eval_task_ids.items():
        for tid in tids:
            env = make_env(args.family, tid)
            env.seed(args.seed * 1000 + tid)
            assert env.observation_space.shape[0] == data.obs_dim, \
                f'env obs dim {env.observation_space.shape[0]} != meta {data.obs_dim}'
            prompt = (data.eval_prompt(tid, device)
                      if args.prompt_mode == 'few_shot' else None)
            if z_rows is not None:
                with torch.no_grad():
                    z = model.encode_prompt(prompt)[0].detach().cpu().numpy()
                assert np.isfinite(z).all(), f'non-finite z, task {tid}'
                z_rows['task_id'].append(tid)
                z_rows['split'].append(split)
                z_rows['z'].append(z.astype(np.float32))
            target = data.rtg_target_for(tid, args.rtg_target)
            rets = []
            sucs = []
            for ep in range(args.episodes):
                ret, length, traj = evaluate_episode_rtg(
                    env, data.obs_dim, data.act_dim, model,
                    max_ep_len=data.max_ep_len, scale=data.rtg_scale,
                    state_mean=data.state_mean, state_std=data.state_std,
                    device=device, target_return=target, prompt=prompt,
                    collect=True, collect_hidden=args.log_hidden,
                    collect_success=args.log_success)
                if hidden_rows is not None:
                    assert np.isfinite(traj['hidden']).all(), \
                        f'non-finite hidden state, task {tid}'
                    hidden_rows.append(traj['hidden'])
                if success_rows is not None:
                    success_rows.append(traj['successes'])
                    # MW episode-success convention: success at ANY timestep
                    ep_suc = float(traj['successes'].max()) if length else 0.0
                    ep_rows['success'].append(ep_suc)
                    sucs.append(ep_suc)
                assert np.isfinite(traj['states']).all(), f'non-finite state, task {tid}'
                assert np.isfinite(traj['actions']).all(), f'non-finite action, task {tid}'
                assert np.isfinite(traj['rewards']).all(), f'non-finite reward, task {tid}'
                rows['task_id'].append(np.full(length, tid, dtype=np.int32))
                rows['split'].append(np.full(length, split, dtype='<U16'))
                rows['episode'].append(np.full(length, ep, dtype=np.int32))
                rows['t'].append(np.arange(length, dtype=np.int32))
                rows['states'].append(traj['states'])
                rows['actions'].append(traj['actions'])
                rows['rewards'].append(traj['rewards'])
                ep_rows['task_id'].append(tid)
                ep_rows['split'].append(split)
                ep_rows['episode'].append(ep)
                ep_rows['return'].append(float(ret))
                ep_rows['length'].append(int(length))
                ep_rows['rtg_target'].append(float(target))
                rets.append(ret)
            per_task_return[tid] = float(np.mean(rets))
            suc_msg = ''
            if per_task_success is not None:
                per_task_success[tid] = float(np.mean(sucs))
                suc_msg = f', success {per_task_success[tid]:.2f}'
            print(f'[{split}] task {tid}: mean return {per_task_return[tid]:.2f}'
                  f'{suc_msg} over {args.episodes} eps ({time.time() - start:.0f}s)')

    out_dir = os.path.join(args.out_root, args.family,
                           f'rollouts_{args.run_name or default_run_name(args.ckpt, it)}')
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.join(out_dir, f'rollout_{args.prompt_mode}')
    extra = {}
    if hidden_rows is not None:
        # (N, n_layer+1, H): per-timestep residual stream at the current s_t
        # token; layer index 0 = post-embed_ln input baseline, -1 = ln_f output
        extra['hidden'] = np.concatenate(hidden_rows, axis=0)
    if success_rows is not None:
        # (N,) per-timestep info['success'] + (n_ep,) any-time episode success
        extra['success'] = np.concatenate(success_rows)
        extra['ep_success'] = np.asarray(ep_rows['success'], dtype=np.float64)
    if z_rows is not None:
        # (n_tasks_evaluated,) task ids / splits + (n_tasks, z_dim) codes
        extra['z_task_id'] = np.asarray(z_rows['task_id'], dtype=np.int32)
        extra['z_split'] = np.asarray(z_rows['split'], dtype='<U16')
        extra['z'] = np.stack(z_rows['z'], axis=0)
    np.savez_compressed(
        stem + '.npz',
        **extra,
        task_id=np.concatenate(rows['task_id']),
        split=np.concatenate(rows['split']),
        episode=np.concatenate(rows['episode']),
        t=np.concatenate(rows['t']),
        states=np.concatenate(rows['states'], axis=0),
        actions=np.concatenate(rows['actions'], axis=0),
        rewards=np.concatenate(rows['rewards']),
        ep_task_id=np.asarray(ep_rows['task_id'], dtype=np.int32),
        ep_split=np.asarray(ep_rows['split'], dtype='<U16'),
        ep_episode=np.asarray(ep_rows['episode'], dtype=np.int32),
        ep_return=np.asarray(ep_rows['return'], dtype=np.float64),
        ep_length=np.asarray(ep_rows['length'], dtype=np.int32),
        ep_rtg_target=np.asarray(ep_rows['rtg_target'], dtype=np.float64),
        theta=thetas_from_manifest(manifest),
    )
    n_steps = int(sum(len(a) for a in rows['t']))
    sidecar = {
        'family': args.family,
        'ckpt': os.path.abspath(args.ckpt),
        'ckpt_iter': it,
        'prompt_mode': args.prompt_mode,
        # D5: prompt COMPOSITION of the checkpoint ('traj' | 'iid'); orthogonal
        # to the few_shot/zero_shot prompt PRESENCE switch above
        'prompt_composition': data.prompt_mode,
        'prompt_length': int(data.prompt_length),
        'seed': args.seed,
        'episodes': args.episodes,
        'eval_task_ids': eval_task_ids,
        'rtg_scale': data.rtg_scale,
        'rtg_target_cli': args.rtg_target,
        'log_hidden': bool(args.log_hidden),
        'hidden_layers': (int(extra['hidden'].shape[1])
                          if hidden_rows is not None else None),
        'log_success': bool(args.log_success),
        'log_z': bool(z_rows is not None),
        'per_task_z': ({int(t): [float(v) for v in zv]
                        for t, zv in zip(z_rows['task_id'], z_rows['z'])}
                       if z_rows is not None else None),
        'n_steps': n_steps,
        'per_task_return_mean': per_task_return,
        'per_task_success_rate': per_task_success,
        'wall_time_s': time.time() - start,
    }
    with open(stem + '.json', 'w') as f:
        json.dump(sidecar, f, indent=2)
    print(f'wrote {stem}.npz ({n_steps} timesteps, '
          f'{len(ep_rows["task_id"])} episodes) + sidecar json')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--ckpt', type=str, required=True)
    parser.add_argument('--family', type=str, required=True,
                        )
    parser.add_argument('--data_dir', type=str,
                        default=os.environ.get('HULLSNAP_DATASETS', 'data'))
    parser.add_argument('--out_root', type=str,
                        default=os.environ.get('HULLSNAP_RESULTS', 'results'))
    parser.add_argument('--run_name', type=str, default=None,
                        help='rollout dir suffix; default <ckpt-dir>_iter<N>')
    parser.add_argument('--prompt_mode', type=str, default='few_shot',
                        choices=['few_shot', 'zero_shot'])
    parser.add_argument('--splits', type=str, default='train,moderate,extreme')
    parser.add_argument('--tasks', type=str, default=None,
                        help='comma-separated explicit task ids (overrides '
                             '--tasks_per_split; each id must belong to a '
                             'requested split)')
    parser.add_argument('--tasks_per_split', type=int, default=0,
                        help='evenly-spaced subsample per split; 0 = all')
    parser.add_argument('--episodes', type=int, default=2)
    parser.add_argument('--log_hidden', action='store_true', default=False,
                        help='opt-in (Task B): also log the per-timestep '
                             'per-layer residual stream at the current s_t '
                             'token into the npz (key "hidden", (N, L, H)); '
                             'default behavior unchanged')
    parser.add_argument('--log_success', action='store_true', default=False,
                        help='opt-in (D4, MW): also log per-timestep '
                             'info["success"] (npz keys "success" (N,) and '
                             '"ep_success" (n_ep,), episode success = max '
                             'over timesteps) + per-task rates in the sidecar')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--device', type=str, default='cpu')
    parser.add_argument('--rtg_target', type=float, default=None)
    parser.add_argument('--rtg_scale', type=float, default=None)
    main(parser.parse_args())

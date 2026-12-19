# Teacher-forced, prompt-only readout (E1b).
#
# WHY. The other readouts (rollout-state probe, action inversion, direct
# behavior readout) are all taken WHILE the agent acts, so the logged states
# follow what the agent does and an "inference failure" cannot be separated
# from an "execution failure". The control: hold the states fixed and change
# only the prompt (replay one fixed trajectory under different prompts).
#
# WHAT. One reference trajectory is held fixed and replayed teacher-forced
# under the prompt of EVERY task:
#   Prompt-DT family (--arch pdt; pdt / statsC / filmB / pdtiid checkpoints,
#     built exactly as eval_rollout.py builds them): at step t the model sees
#     the reference states s_0..s_t, the reference actions a_0..a_{t-1} as the
#     "previous actions", the reference RTG stream, timesteps 0..t and the
#     task's prompt, through the SAME model.get_action(...) call that
#     hullsnap/rollout.py:evaluate_episode_rtg makes. We record the residual
#     stream at the current s_t token (n_layer+1, H) and the PREDICTED action
#     a_hat_t. Nothing is executed in an environment, and the predicted action
#     is NOT fed back (the next step sees the reference action instead).
#   mini-DPT (--arch dpt): the reference states are the query states; the
#     task's few-shot offline context is built exactly as
#     dpt_common.DPTFamilyData.build_eval_context does (RandomState(977000 +
#     tid)); per step we record the residual stream at the LAST token (the
#     prediction site, = eval_rollout_dpt.py 'hidden') and a_hat_t, and
#     post hoc the query-token stream ('hidden_query', written to
#     qtok_<mode>.npz as eval_rollout_dpt.py does). Under teacher forcing the
#     query-token stream is identical for every task by construction (it is a
#     pure function of s_t), so its probe is the trivial no-information control.
# Because states, previous actions and RTG are identical for every task, any
# task information in the hidden state or in a_hat_t came through the prompt.
#
# OUTPUT. npz + json sidecar with the SAME key names and dtypes as
# eval_rollout.py (pdt) / eval_rollout_dpt.py (dpt), so scripts/probe_rollout.py
# and scripts/invert_actions.py load it unchanged:
#   <out_root>/<family>/rollouts_<run_name>/rollout_<prompt_mode>.npz  (+ .json)
#   <out_root>/<family>/rollouts_<run_name>/qtok_<prompt_mode>.npz     (dpt only)
# Meaning of the columns under teacher forcing (also in the sidecar block
# "teacher_forced"):
#   states        the fixed reference states, RAW un-normalized (same as
#                 eval_rollout.py stores), repeated per (task, prompt)
#   actions       the PREDICTED actions a_hat_t (never executed)
#   rewards       the reference rewards (identical for every row)
#   episode       prompt index k; k = 0 is EXACTLY the few_shot eval prompt /
#                 eval context, k >= 1 are further prompt-bank entries (pdt,
#                 'traj' composition, ordered by return) or further seeded
#                 draws (pdt 'iid' composition; dpt contexts)
#   ep_return     return of the reference trajectory (sum of its rewards)
#   ep_rtg_target the RTG start value fed to the model (NaN for dpt)
#
# REFERENCE TRAJECTORY.
#   --ref_task <id> --ref_rule best_det   highest-return DETERMINISTIC trajectory
#                                         of task<id>.pkl (default rule)
#   --ref_task <id> --ref_rule best_any   highest-return trajectory, any kind
#   --ref_npz <rollout.npz> --ref_episode k [--ref_task <id>]
#                                         a logged rollout episode: k indexes the
#                                         npz's ep_* arrays (global episode), or,
#                                         with --ref_task, the per-task episode
#   default --ref_task = central train task = sorted(train)[(n_train - 1) // 2]
#   (cheetah-vel-custom: 19, theta 2.0; pass --ref_task for an OOD reference).
#
# RTG STREAM (pdt only; mini-DPT has no return token).
#   --rtg_mode ref    (default) start = data.rtg_target_for(ref_task) (or the
#                     logged ep_rtg_target of the --ref_npz episode), then
#                     decremented by the reference rewards: identical for
#                     every task and prompt
#   --rtg_mode const  --rtg_target X start, same decrement, identical for all
#   --rtg_mode task   eval_rollout.py convention: the EVALUATED task's own
#                     target (leaks task identity through the RTG token; only
#                     for the E2 comparison, never the default)
#
# CONTROL. --prompt_mode zero_shot drops the prompt (pdt: prompt=None exactly
# as eval_rollout.py zero_shot; dpt: empty context). Every task then sees a
# bit-identical input, so a probe fitted on it can carry no task information.
#
# Run (CPU is enough, no MuJoCo needed):
#   CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 \
#   python scripts/teacher_forced_readout.py \
#       --arch pdt --ckpt .../pdt_seed0/model_final.pt --family cheetah-vel-custom \
#       --out_root $HULLSNAP_DATA/rebuttal/analysis_tf --torch_threads 4
import sys

import argparse
import json
import os
import pickle
import random
import time

import numpy as np
import torch

HULLSNAP_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if HULLSNAP_ROOT not in sys.path:
    sys.path.insert(0, HULLSNAP_ROOT)

from hullsnap.dt_common import (  # noqa: E402
    IID_PROMPT_BASE_SEED, load_dt_checkpoint, load_family,
    load_manifest_splits, load_meta, subsample_tasks, thetas_from_manifest)

# seed offset between successive EXTRA prompts/contexts (k >= 1) of one task;
# k = 0 always uses the unchanged eval seed (IID_PROMPT_BASE_SEED + tid for
# the iid Prompt-DT prompt, dpt_common.EVAL_CONTEXT_BASE_SEED + tid for the
# mini-DPT context), so prompt index 0 is bit-identical to the eval protocol.
EXTRA_SEED_STRIDE = 1_000_000


# ---------------------------------------------------------------------------
# task resolution (verbatim logic of eval_rollout.py / eval_rollout_dpt.py)
# ---------------------------------------------------------------------------

def resolve_tasks(args, splits):
    """{split: [task ids]}, in a deterministic order (eval_rollout.py)."""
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


def central_train_task(splits):
    tr = sorted(splits['train'])
    return int(tr[(len(tr) - 1) // 2])


# ---------------------------------------------------------------------------
# reference trajectory
# ---------------------------------------------------------------------------

def load_reference(args, fam_dir, splits, max_ep_len, obs_dim, act_dim):
    """-> dict(states (T,S) raw f32, actions (T,A) f32, rewards (T,) f32,
    task, info). T <= max_ep_len (and <= --max_steps when given)."""
    info = {}
    if args.ref_npz:
        z = np.load(args.ref_npz, allow_pickle=False)
        if args.ref_task is not None:
            tid, ep = int(args.ref_task), int(args.ref_episode)
            k = np.where((z['ep_task_id'] == tid) & (z['ep_episode'] == ep))[0]
            if len(k) != 1:
                raise ValueError(f'{args.ref_npz}: task {tid} episode {ep} '
                                 f'matches {len(k)} ep rows')
            k = int(k[0])
        else:
            k = int(args.ref_episode)
            tid, ep = int(z['ep_task_id'][k]), int(z['ep_episode'][k])
        m = (z['task_id'] == tid) & (z['episode'] == ep)
        order = np.argsort(z['t'][m], kind='stable')
        states = z['states'][m][order].astype(np.float32)
        actions = z['actions'][m][order].astype(np.float32)
        rewards = z['rewards'][m][order].astype(np.float32)
        rtg_logged = float(z['ep_rtg_target'][k]) if 'ep_rtg_target' in z.files \
            else float('nan')
        info.update({
            'source': 'npz', 'ref_npz': os.path.abspath(args.ref_npz),
            'ref_npz_ep_index': k, 'ref_episode': ep,
            'ref_logged_return': float(z['ep_return'][k]),
            'ref_logged_rtg_target': rtg_logged,
        })
    else:
        tid = int(args.ref_task) if args.ref_task is not None \
            else central_train_task(splits)
        with open(os.path.join(fam_dir, f'task{tid}.pkl'), 'rb') as f:
            trajs = pickle.load(f)
        if args.ref_rule == 'best_det':
            cands = [i for i, t in enumerate(trajs)
                     if bool(np.asarray(t.get('deterministic', False)).item())]
            if not cands:
                print(f'WARNING: task {tid} has no deterministic trajectory; '
                      'falling back to best_any')
                cands = list(range(len(trajs)))
        else:
            cands = list(range(len(trajs)))
        rets = np.array([float(trajs[i]['rewards'].sum()) for i in cands])
        j = cands[int(np.argmax(rets))]
        traj = trajs[j]
        states = np.asarray(traj['observations'], dtype=np.float32)
        actions = np.asarray(traj['actions'], dtype=np.float32)
        rewards = np.asarray(traj['rewards'], dtype=np.float32)
        info.update({
            'source': f'dataset_{args.ref_rule}',
            'ref_pkl': os.path.join(fam_dir, f'task{tid}.pkl'),
            'ref_traj_index': int(j),
            'ref_traj_source': str(np.asarray(traj.get('source', '')).item())
            if 'source' in traj else None,
            'ref_traj_deterministic': bool(np.asarray(
                traj.get('deterministic', False)).item()),
            'n_candidates': len(cands),
            'ref_candidate_return_max': float(rets.max()),
            'ref_candidate_return_min': float(rets.min()),
        })
        del trajs
    assert states.shape[1] == obs_dim and actions.shape[1] == act_dim, \
        f'reference dims {states.shape[1]}/{actions.shape[1]} != meta ' \
        f'{obs_dim}/{act_dim}'
    T = min(len(states), len(actions), len(rewards), max_ep_len)
    if args.max_steps and args.max_steps > 0:
        T = min(T, int(args.max_steps))
    for name, arr in (('states', states), ('actions', actions), ('rewards', rewards)):
        assert np.isfinite(arr[:T]).all(), f'non-finite reference {name}'
    info.update({'ref_task': tid, 'ref_length': int(T),
                 'ref_return': float(rewards[:T].sum()),
                 'ref_full_length': int(len(rewards))})
    return {'states': states[:T], 'actions': actions[:T], 'rewards': rewards[:T],
            'task': tid, 'T': T, 'info': info}


def rtg_stream_np(start, rewards, scale):
    """R_0 = start/scale, R_{t+1} = R_t - r_t/scale, float32 like the rollout
    (hullsnap/rollout.py: pred_return = target_returns[0, -1] - reward/scale)."""
    out = np.empty(len(rewards) + 1, dtype=np.float32)
    out[0] = np.float32(start / scale)
    for t, r in enumerate(rewards):
        out[t + 1] = np.float32(out[t] - np.float32(r / scale))
    return out


# ---------------------------------------------------------------------------
# Prompt-DT: prompts + teacher-forced replay
# ---------------------------------------------------------------------------

def pdt_prompt(data, tid, k, device):
    """Prompt k of task tid as the 7-tuple of (1, prompt_length, .) tensors.

    'traj' composition: prompt-bank entries ordered by return (stable, so k = 0
    is bank[prompt_best] = the few_shot eval prompt bit for bit), each cut as
    FamilyData._prompt_segment_traj cuts it (tail segment, rtg[:-1]).
    'iid' composition: k = 0 is FamilyData.iid_eval_prompt_row (the eval
    prompt); k >= 1 redraws with RandomState(IID_PROMPT_BASE_SEED + tid +
    k * EXTRA_SEED_STRIDE) over the same pool. Returns (prompt, meta)."""
    if data.prompt_mode == 'iid':
        if k == 0:
            row = data.iid_eval_prompt_row(tid)
            meta = {'kind': 'iid_eval', 'seed': IID_PROMPT_BASE_SEED + tid}
        else:
            was_loaded = tid in data.trajs
            d = data.flat_task(tid)
            seed = IID_PROMPT_BASE_SEED + tid + k * EXTRA_SEED_STRIDE
            rng = np.random.RandomState(seed)
            idx = d['pool'][rng.randint(0, len(d['pool']),
                                        size=data.prompt_length)]
            row = tuple(np.ascontiguousarray(x)
                        for x in data._iid_prompt_row(tid, idx))
            if not was_loaded:
                for cache in (data.trajs, data.traj_lens, data.p_sample,
                              data._flat):
                    cache.pop(tid, None)
            meta = {'kind': 'iid_extra', 'seed': seed}
        return data._stack([row], device), meta
    bank = data.prompt_bank[tid]
    rets = np.array([float(t['rewards'].sum()) for t in bank])
    order = np.argsort(-rets, kind='stable')
    if k >= len(bank):
        raise IndexError(f'task {tid}: prompt bank has {len(bank)} entries, '
                         f'asked for index {k}')
    j = int(order[k])
    traj = bank[j]
    si = max(0, traj['rewards'].shape[0] - data.prompt_length - 1)
    s, a, r, d, rtg, ts, mask = data._segment(traj, si, data.prompt_length)
    row = (s, a, r, d, rtg[:-1], ts, mask)
    meta = {'kind': 'bank', 'bank_index': j, 'bank_return': float(rets[j]),
            'bank_source': str(np.asarray(traj.get('source', '')).item())
            if 'source' in traj else None}
    return data._stack([row], device), meta


def prompts_equal(p, q):
    return all(a.shape == b.shape and torch.equal(a, b) for a, b in zip(p, q))


@torch.no_grad()
def pdt_teacher_forced(model, ref, prompt, rtg, data, device):
    """Replay the reference under one prompt. Returns (a_hat (T,A) f32,
    hidden (T, n_layer+1, H) f32). Tensor construction mirrors
    hullsnap/rollout.py:evaluate_episode_rtg step for step, except that the
    reference action replaces the emitted one after each prediction."""
    model.eval()
    T = ref['T']
    act_dim = data.act_dim
    state_mean = torch.from_numpy(data.state_mean).to(device=device)
    state_std = torch.from_numpy(data.state_std).to(device=device)
    S = torch.from_numpy(ref['states']).to(device)                 # (T, S) raw
    S_norm = (S - state_mean) / state_std
    A = torch.from_numpy(ref['actions']).to(device)                # (T, A)
    Rw = torch.from_numpy(ref['rewards']).to(device)               # (T,)
    rtg_t = torch.from_numpy(rtg).to(device)                       # (T+1,)
    ts_all = torch.arange(T, device=device, dtype=torch.long)
    zero_a = torch.zeros((1, act_dim), device=device, dtype=torch.float32)
    zero_r = torch.zeros(1, device=device, dtype=torch.float32)
    acts, hids = [], []
    for t in range(T):
        states = S_norm[:t + 1]
        actions = torch.cat([A[:t], zero_a], dim=0)      # a_0..a_{t-1}, 0
        rewards = torch.cat([Rw[:t], zero_r])            # unused by the model
        target_returns = rtg_t[:t + 1].reshape(1, t + 1)
        timesteps = ts_all[:t + 1].reshape(1, t + 1)
        action, hs = model.get_action(
            states, actions, rewards, target_returns, timesteps,
            prompt=prompt, return_hidden_states=True)
        acts.append(action.detach().cpu().numpy().astype(np.float32))
        hids.append(torch.stack(hs, dim=0).detach().cpu().numpy().astype(np.float32))
    return np.stack(acts, axis=0), np.stack(hids, axis=0)


def run_pdt(args, device):
    data, manifest = load_family(args.data_dir, args.family, K=1, prompt_length=1,
                                 rtg_scale=args.rtg_scale)
    model, ckpt_args, it = load_dt_checkpoint(
        args.ckpt, data.obs_dim, data.act_dim, data.max_ep_len, device=args.device)
    if ckpt_args.get('family') not in (None, args.family):
        print(f'WARNING: ckpt was trained on family {ckpt_args.get("family")!r}, '
              f'reading out on {args.family!r}')
    data.K = int(ckpt_args['K'])
    data.prompt_length = int(ckpt_args['prompt_length'])
    data.prompt_mode = ckpt_args.get('prompt_mode', 'traj')
    print(f'loaded {args.ckpt} (iter {it}); mode={getattr(model, "mode", "?")} '
          f'K={data.K} prompt_length={data.prompt_length} '
          f'prompt_mode={data.prompt_mode} rtg_scale={data.rtg_scale}')

    eval_task_ids = resolve_tasks(args, data.splits)
    all_tids = [t for v in eval_task_ids.values() for t in v]
    few_shot = args.prompt_mode == 'few_shot'
    n_prompts = int(args.n_prompts) if few_shot else 1
    if few_shot and data.prompt_mode == 'traj':
        data.load_prompt_bank(sorted(set(all_tids)))
        n_bank = min(len(data.prompt_bank[t]) for t in all_tids)
        if n_prompts > n_bank:
            print(f'WARNING: --n_prompts {n_prompts} > smallest prompt bank '
                  f'{n_bank}; using {n_bank}')
            n_prompts = n_bank

    fam_dir = os.path.join(args.data_dir, args.family)
    ref = load_reference(args, fam_dir, data.splits, data.max_ep_len,
                         data.obs_dim, data.act_dim)
    T = ref['T']
    theta = thetas_from_manifest(manifest)
    print(f'reference: task {ref["task"]} (theta {theta[ref["task"]].tolist()}), '
          f'{ref["info"]["source"]}, T={T}, return {ref["info"]["ref_return"]:.3f}')

    # RTG start value(s)
    if args.rtg_mode == 'ref':
        logged = ref['info'].get('ref_logged_rtg_target', float('nan'))
        start = (float(logged) if np.isfinite(logged)
                 else data.rtg_target_for(ref['task'], None))
        rtg_fixed = rtg_stream_np(start, ref['rewards'], data.rtg_scale)
    elif args.rtg_mode == 'const':
        if args.rtg_target is None:
            raise ValueError('--rtg_mode const needs --rtg_target')
        start = float(args.rtg_target)
        rtg_fixed = rtg_stream_np(start, ref['rewards'], data.rtg_scale)
    else:  # 'task': eval_rollout.py's per-task target (leaky; E2 comparison)
        start, rtg_fixed = None, None
    print(f'rtg_mode={args.rtg_mode}'
          + (f' start={start:.4f} (R_0={rtg_fixed[0]:.5f}, R_T={rtg_fixed[-1]:.5f})'
             if rtg_fixed is not None else ' (per evaluated task)'))

    log_z = (getattr(model, 'mode', '') == 'context_z' and few_shot)
    rows = {k: [] for k in ('task_id', 'split', 'episode', 't',
                            'states', 'actions', 'rewards')}
    hidden_rows = []
    z_rows = {'task_id': [], 'split': [], 'episode': [], 'z': []} if log_z else None
    ep_rows = {k: [] for k in ('task_id', 'split', 'episode', 'return',
                               'length', 'rtg_target')}
    prompt_meta = {}
    self_checks = {}
    start_time = time.time()
    for split, tids in eval_task_ids.items():
        for tid in tids:
            if args.rtg_mode == 'task':
                tstart = data.rtg_target_for(tid, args.rtg_target)
                rtg = rtg_stream_np(tstart, ref['rewards'], data.rtg_scale)
            else:
                tstart, rtg = start, rtg_fixed
            for k in range(n_prompts):
                if few_shot:
                    prompt, pmeta = pdt_prompt(data, tid, k, device)
                    if k == 0 and 'prompt0_equals_eval_prompt' not in self_checks:
                        # prompt index 0 must be the few_shot eval prompt bit for bit
                        ok = prompts_equal(prompt, data.eval_prompt(tid, device))
                        self_checks['prompt0_equals_eval_prompt'] = bool(ok)
                        self_checks['prompt0_check_task'] = int(tid)
                        assert ok, f'prompt 0 of task {tid} != data.eval_prompt'
                    prompt_meta.setdefault(int(tid), []).append(pmeta)
                else:
                    prompt = None
                if z_rows is not None:
                    z = model.encode_prompt(prompt)[0].detach().cpu().numpy()
                    assert np.isfinite(z).all(), f'non-finite z, task {tid}'
                    z_rows['task_id'].append(tid)
                    z_rows['split'].append(split)
                    z_rows['episode'].append(k)
                    z_rows['z'].append(z.astype(np.float32))
                a_hat, hid = pdt_teacher_forced(model, ref, prompt, rtg, data, device)
                assert np.isfinite(a_hat).all(), f'non-finite a_hat, task {tid}'
                assert np.isfinite(hid).all(), f'non-finite hidden, task {tid}'
                rows['task_id'].append(np.full(T, tid, dtype=np.int32))
                rows['split'].append(np.full(T, split, dtype='<U16'))
                rows['episode'].append(np.full(T, k, dtype=np.int32))
                rows['t'].append(np.arange(T, dtype=np.int32))
                rows['states'].append(ref['states'])
                rows['actions'].append(a_hat)
                rows['rewards'].append(ref['rewards'])
                hidden_rows.append(hid)
                ep_rows['task_id'].append(tid)
                ep_rows['split'].append(split)
                ep_rows['episode'].append(k)
                ep_rows['return'].append(float(ref['info']['ref_return']))
                ep_rows['length'].append(int(T))
                ep_rows['rtg_target'].append(float(tstart))
            print(f'[{split}] task {tid}: {n_prompts} prompt(s) x {T} steps '
                  f'({time.time() - start_time:.0f}s)', flush=True)

    run_name = args.run_name or default_run_name(args.ckpt, it)
    if args.run_tag:
        run_name = f'{run_name}_{args.run_tag}'
    out_dir = os.path.join(args.out_root, args.family, f'rollouts_{run_name}')
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.join(out_dir, f'rollout_{args.prompt_mode}')
    extra = {'hidden': np.concatenate(hidden_rows, axis=0)}
    if z_rows is not None:
        extra['z_task_id'] = np.asarray(z_rows['task_id'], dtype=np.int32)
        extra['z_split'] = np.asarray(z_rows['split'], dtype='<U16')
        extra['z_episode'] = np.asarray(z_rows['episode'], dtype=np.int32)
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
        theta=theta,
    )
    n_steps = int(sum(len(a) for a in rows['t']))
    wall = time.time() - start_time
    sidecar = {
        'family': args.family,
        'ckpt': os.path.abspath(args.ckpt),
        'ckpt_iter': it,
        'prompt_mode': args.prompt_mode,
        'prompt_composition': data.prompt_mode,
        'prompt_length': int(data.prompt_length),
        'seed': args.seed,
        'episodes': n_prompts,
        'eval_task_ids': eval_task_ids,
        'rtg_scale': data.rtg_scale,
        'rtg_target_cli': args.rtg_target,
        'log_hidden': True,
        'hidden_layers': int(extra['hidden'].shape[1]),
        'log_success': False,
        'log_z': bool(z_rows is not None),
        'per_task_z': ({int(t): [float(v) for v in zv]
                        for t, e, zv in zip(z_rows['task_id'], z_rows['episode'],
                                            z_rows['z']) if e == 0}
                       if z_rows is not None else None),
        'n_steps': n_steps,
        'per_task_return_mean': {int(t): float(ref['info']['ref_return'])
                                 for t in all_tids},
        'per_task_success_rate': None,
        'wall_time_s': wall,
        'teacher_forced': teacher_forced_block(
            args, ref, theta, n_prompts, self_checks,
            rtg_mode=args.rtg_mode, rtg_start=start,
            rtg_R0=(float(rtg_fixed[0]) if rtg_fixed is not None else None),
            rtg_RT=(float(rtg_fixed[-1]) if rtg_fixed is not None else None),
            prompt_source=('none' if not few_shot else
                           ('bank_by_return' if data.prompt_mode == 'traj'
                            else 'iid_seeded')),
            prompt_meta=prompt_meta, model_mode=getattr(model, 'mode', None)),
    }
    with open(stem + '.json', 'w') as f:
        json.dump(sidecar, f, indent=2)
    print(f'wrote {stem}.npz ({n_steps} timesteps, {len(ep_rows["task_id"])} '
          f'(task, prompt) episodes, hidden {extra["hidden"].shape}) + sidecar; '
          f'wall {wall:.1f}s')
    return stem + '.npz'


def teacher_forced_block(args, ref, theta, n_prompts, self_checks, **kw):
    info = dict(ref['info'])
    info['ref_theta'] = [float(v) for v in theta[ref['task']]]
    block = {
        'arch': args.arch,
        'reference': info,
        'ref_rule': args.ref_rule if not args.ref_npz else None,
        'n_prompts': n_prompts,
        'extra_seed_stride': EXTRA_SEED_STRIDE,
        'max_steps': args.max_steps,
        'states_semantics': 'fixed reference states (raw), identical for every '
                            '(task, prompt) row',
        'actions_semantics': 'PREDICTED a_hat_t under teacher forcing (never '
                             'executed; next step sees the reference action)',
        'rewards_semantics': 'reference rewards (identical for every row)',
        'episode_semantics': 'prompt / context index k; k = 0 is the few_shot '
                             'eval prompt (pdt) / eval context (dpt)',
        'ep_return_semantics': 'return of the reference trajectory',
        'self_checks': self_checks,
    }
    block.update(kw)
    return block


# ---------------------------------------------------------------------------
# mini-DPT: contexts + teacher-forced replay
# ---------------------------------------------------------------------------

def dpt_context(data, flat, tid, k):
    """Context k of task tid. k = 0 reproduces DPTFamilyData.build_eval_context
    bit for bit (same RandomState(EVAL_CONTEXT_BASE_SEED + tid), same pool,
    same call); k >= 1 redraws with seed + k * EXTRA_SEED_STRIDE."""
    from hullsnap.dpt_common import EVAL_CONTEXT_BASE_SEED
    seed = EVAL_CONTEXT_BASE_SEED + tid + k * EXTRA_SEED_STRIDE
    rng = np.random.RandomState(seed)
    ci = flat['ctx_pool'][rng.randint(0, len(flat['ctx_pool']), size=data.H)]
    ctx_rew = flat['rew'][ci][None, :, None].astype(np.float32)
    if data.reward_scale != 1.0:
        ctx_rew = ctx_rew / np.float32(data.reward_scale)
    ctx = {
        'context_states': torch.from_numpy(flat['norm_obs'][ci][None]),
        'context_actions': torch.from_numpy(flat['act'][ci][None]),
        'context_next_states': torch.from_numpy(flat['norm_obs'][ci + 1][None]),
        'context_rewards': torch.from_numpy(ctx_rew),
    }
    return ctx, {'kind': 'eval_context' if k == 0 else 'extra_context',
                 'seed': int(seed)}


def contexts_equal(a, b):
    return all(a[k].shape == b[k].shape and torch.equal(a[k], b[k]) for k in a)


@torch.no_grad()
def query_token_stream(model, raw_states, state_mean, state_std, device,
                       chunk=2048):
    """(N, n_layer+1, d) residual stream at the QUERY token (position 0);
    local copy of eval_rollout_dpt.query_token_stream (position 0 attends only
    to itself under the causal mask, so the empty-context forward is exact)."""
    norm = (raw_states.astype(np.float32) - state_mean) / state_std
    out = []
    for i in range(0, len(norm), chunk):
        q = torch.from_numpy(norm[i:i + chunk]).to(device)
        _, hs = model(q, None, None, None, None, return_hidden_states=True)
        out.append(torch.stack([h[:, 0] for h in hs], dim=1
                               ).detach().cpu().numpy().astype(np.float32))
    return np.concatenate(out, axis=0)


@torch.no_grad()
def dpt_teacher_forced(model, ref, ctx, state_mean, state_std, device):
    """Per-step model.get_action on the fixed query states under one fixed
    context (mirrors dpt_common.evaluate_episode_dpt's few_shot step)."""
    model.eval()
    mean_t = torch.from_numpy(state_mean).to(device=device)
    std_t = torch.from_numpy(state_std).to(device=device)
    S = torch.from_numpy(ref['states']).to(device)
    acts, hids = [], []
    for t in range(ref['T']):
        norm_state = (S[t] - mean_t) / std_t
        action_t, hs = model.get_action(norm_state, return_hidden_states=True, **ctx)
        acts.append(action_t.detach().cpu().numpy().astype(np.float32))
        hids.append(torch.stack(hs, dim=0).detach().cpu().numpy().astype(np.float32))
    return np.stack(acts, axis=0), np.stack(hids, axis=0)


def run_dpt(args, device):
    from hullsnap.dpt_common import (
        DPTFamilyData, EVAL_CONTEXT_BASE_SEED, eval_context_to,
        load_dpt_checkpoint)
    fam_dir = os.path.join(args.data_dir, args.family)
    with open(os.path.join(fam_dir, 'manifest.json')) as f:
        manifest = json.load(f)
    with open(os.path.join(fam_dir, 'meta.json')) as f:
        meta = load_meta(json.load(f))
    splits = load_manifest_splits(manifest)
    model, ckpt_args, it = load_dpt_checkpoint(
        args.ckpt, meta['obs_dim'], meta['act_dim'], device=str(device))
    if ckpt_args.get('family') not in (None, args.family):
        print(f'WARNING: ckpt trained on {ckpt_args.get("family")!r}, '
              f'reading out on {args.family!r}')
    H = int(ckpt_args['context_horizon'])
    reward_scale = float(ckpt_args.get('reward_scale') or 1.0)
    data = DPTFamilyData(args.data_dir, args.family, meta, splits,
                         context_horizon=H,
                         max_trajs_per_task=ckpt_args.get('max_trajs_per_task', 0),
                         reward_scale=reward_scale)
    print(f'loaded {args.ckpt} (iter {it}); H={H} '
          f'{ckpt_args["n_layer"]}L/{ckpt_args["n_head"]}H/'
          f'{ckpt_args["embed_dim"]}d reward_scale={reward_scale}')

    eval_task_ids = resolve_tasks(args, splits)
    all_tids = [t for v in eval_task_ids.values() for t in v]
    few_shot = args.prompt_mode == 'few_shot'
    n_prompts = int(args.n_prompts) if few_shot else 1
    ref = load_reference(args, fam_dir, splits, data.max_ep_len,
                         data.obs_dim, data.act_dim)
    T = ref['T']
    theta = thetas_from_manifest(manifest)
    print(f'reference: task {ref["task"]} (theta {theta[ref["task"]].tolist()}), '
          f'{ref["info"]["source"]}, T={T}, return {ref["info"]["ref_return"]:.3f}')
    empty_ctx = {'context_states': None, 'context_actions': None,
                 'context_next_states': None, 'context_rewards': None}

    rows = {k: [] for k in ('task_id', 'split', 'episode', 't',
                            'states', 'actions', 'rewards')}
    hidden_rows = []
    ep_rows = {k: [] for k in ('task_id', 'split', 'episode', 'return', 'length')}
    ctx_meta = {}
    self_checks = {}
    start_time = time.time()
    for split, tids in eval_task_ids.items():
        for tid in tids:
            flat = None
            if few_shot:
                flat = data.tasks.get(tid)
                if flat is None:
                    flat = data._flatten_task(tid, keep_raw_obs=False)
            for k in range(n_prompts):
                if few_shot:
                    ctx_cpu, cmeta = dpt_context(data, flat, tid, k)
                    if k == 0 and 'context0_equals_eval_context' not in self_checks:
                        ok = contexts_equal(ctx_cpu, data.build_eval_context(tid))
                        self_checks['context0_equals_eval_context'] = bool(ok)
                        self_checks['context0_check_task'] = int(tid)
                        assert ok, f'context 0 of task {tid} != build_eval_context'
                        data.eval_contexts.pop(tid, None)
                    ctx = eval_context_to(ctx_cpu, device)
                    if args.context_len:
                        ctx = {kk: v[:, :args.context_len] for kk, v in ctx.items()}
                    ctx_meta.setdefault(int(tid), []).append(cmeta)
                else:
                    ctx = empty_ctx
                a_hat, hid = dpt_teacher_forced(model, ref, ctx, data.state_mean,
                                                data.state_std, device)
                assert np.isfinite(a_hat).all(), f'non-finite a_hat, task {tid}'
                assert np.isfinite(hid).all(), f'non-finite hidden, task {tid}'
                rows['task_id'].append(np.full(T, tid, dtype=np.int32))
                rows['split'].append(np.full(T, split, dtype='<U16'))
                rows['episode'].append(np.full(T, k, dtype=np.int32))
                rows['t'].append(np.arange(T, dtype=np.int32))
                rows['states'].append(ref['states'])
                rows['actions'].append(a_hat)
                rows['rewards'].append(ref['rewards'])
                hidden_rows.append(hid)
                ep_rows['task_id'].append(tid)
                ep_rows['split'].append(split)
                ep_rows['episode'].append(k)
                ep_rows['return'].append(float(ref['info']['ref_return']))
                ep_rows['length'].append(int(T))
            del flat
            print(f'[{split}] task {tid}: {n_prompts} context(s) x {T} steps '
                  f'({time.time() - start_time:.0f}s)', flush=True)

    states = np.concatenate(rows['states'], axis=0)
    extra = {'hidden': np.concatenate(hidden_rows, axis=0)}
    extra['hidden_query'] = query_token_stream(
        model, states, data.state_mean, data.state_std, device)
    assert extra['hidden'].shape == extra['hidden_query'].shape, \
        'readout/query hidden shape mismatch'
    payload = dict(
        task_id=np.concatenate(rows['task_id']),
        split=np.concatenate(rows['split']),
        episode=np.concatenate(rows['episode']),
        t=np.concatenate(rows['t']),
        states=states,
        actions=np.concatenate(rows['actions'], axis=0),
        rewards=np.concatenate(rows['rewards']),
        ep_task_id=np.asarray(ep_rows['task_id'], dtype=np.int32),
        ep_split=np.asarray(ep_rows['split'], dtype='<U16'),
        ep_episode=np.asarray(ep_rows['episode'], dtype=np.int32),
        ep_return=np.asarray(ep_rows['return'], dtype=np.float64),
        ep_length=np.asarray(ep_rows['length'], dtype=np.int32),
        ep_rtg_target=np.full(len(ep_rows['task_id']), np.nan),
        theta=theta,
    )
    run_name = args.run_name or default_run_name(args.ckpt, it)
    if args.run_tag:
        run_name = f'{run_name}_{args.run_tag}'
    out_dir = os.path.join(args.out_root, args.family, f'rollouts_{run_name}')
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.join(out_dir, f'rollout_{args.prompt_mode}')
    np.savez_compressed(stem + '.npz', **extra, **payload)
    q = dict(payload)
    q['hidden'] = extra['hidden_query']
    np.savez_compressed(os.path.join(out_dir, f'qtok_{args.prompt_mode}.npz'), **q)
    n_steps = int(len(payload['t']))
    wall = time.time() - start_time
    sidecar = {
        'family': args.family, 'arch': 'mini_dpt',
        'ckpt': os.path.abspath(args.ckpt), 'ckpt_iter': it,
        'protocol': args.prompt_mode,
        'context_horizon': H,
        'reward_norm': ckpt_args.get('reward_norm', 'raw'),
        'reward_scale': reward_scale,
        'context_len_used': ((args.context_len or H) if few_shot else 0),
        'eval_context_base_seed': EVAL_CONTEXT_BASE_SEED if few_shot else None,
        'seed': args.seed, 'episodes': n_prompts,
        'eval_task_ids': eval_task_ids,
        'log_hidden': True,
        'hidden_layers': int(extra['hidden'].shape[1]),
        'hidden_readout_position': 'last token (query + full context)',
        'hidden_query_position': 'token 0 (query only; causal-mask exact; '
                                 'identical for every task under teacher '
                                 'forcing because the query states are fixed)',
        'n_steps': n_steps,
        'per_task_return_mean': {int(t): float(ref['info']['ref_return'])
                                 for t in all_tids},
        'context_velocity_audit': None,
        'wall_time_s': wall,
        'teacher_forced': teacher_forced_block(
            args, ref, theta, n_prompts, self_checks,
            rtg_mode=None, context_len=(args.context_len or H) if few_shot else 0,
            prompt_source=('eval_context_seeded' if few_shot else 'none'),
            context_meta=ctx_meta),
    }
    with open(stem + '.json', 'w') as f:
        json.dump(sidecar, f, indent=2)
    print(f'wrote {stem}.npz ({n_steps} timesteps, {len(ep_rows["task_id"])} '
          f'(task, context) episodes, hidden {extra["hidden"].shape}) + '
          f'qtok_{args.prompt_mode}.npz + sidecar; wall {wall:.1f}s')
    return stem + '.npz'


def main(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.torch_threads and args.torch_threads > 0:
        torch.set_num_threads(int(args.torch_threads))
    device = torch.device(args.device
                          if ('cuda' not in args.device
                              or torch.cuda.is_available()) else 'cpu')
    if args.ref_npz is None and args.ref_rule not in ('best_det', 'best_any'):
        raise ValueError(f'unknown --ref_rule {args.ref_rule!r}')
    t0 = time.time()
    if args.arch == 'pdt':
        out = run_pdt(args, device)
    else:
        out = run_dpt(args, device)
    print(f'done: {out} (total {time.time() - t0:.1f}s incl. loading)')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arch', type=str, required=True, choices=['pdt', 'dpt'],
                        help='pdt = UnifiedDT checkpoints (train_pdt.py: pdt / '
                             'statsC / filmB / pdtiid); dpt = mini-DPT '
                             '(train_dpt.py)')
    parser.add_argument('--ckpt', type=str, required=True)
    parser.add_argument('--family', type=str, required=True)
    parser.add_argument('--data_dir', type=str,
                        default=os.environ.get('HULLSNAP_DATASETS', 'data'))
    parser.add_argument('--out_root', type=str,
                        default=os.environ.get('HULLSNAP_RESULTS', 'results') + '_tf')
    parser.add_argument('--run_name', type=str, default=None,
                        help='rollout dir suffix; default <ckpt-dir>_iter<N> '
                             '(eval_rollout.py convention)')
    parser.add_argument('--run_tag', type=str, default=None,
                        help='appended to the run name (e.g. ref35 for an OOD '
                             'reference) so several references of one ckpt '
                             'do not overwrite each other')
    parser.add_argument('--prompt_mode', type=str, default='few_shot',
                        choices=['few_shot', 'zero_shot'],
                        help='zero_shot = no prompt / empty context control')
    parser.add_argument('--splits', type=str, default='train,moderate,extreme')
    parser.add_argument('--tasks', type=str, default=None,
                        help='comma-separated explicit task ids (overrides '
                             '--tasks_per_split; each id must belong to a '
                             'requested split)')
    parser.add_argument('--tasks_per_split', type=int, default=0,
                        help='evenly-spaced subsample per split; 0 = all')
    parser.add_argument('--n_prompts', type=int, default=3,
                        help='prompts (pdt) / contexts (dpt) per task; index 0 '
                             'is always the few_shot eval prompt/context')
    # reference trajectory
    parser.add_argument('--ref_task', type=int, default=None,
                        help='task whose offline data supplies the reference '
                             '(default: central train task); with --ref_npz, '
                             'the task filter for --ref_episode')
    parser.add_argument('--ref_rule', type=str, default='best_det',
                        choices=['best_det', 'best_any'],
                        help='best_det = highest-return deterministic '
                             'trajectory of task<ref_task>.pkl')
    parser.add_argument('--ref_npz', type=str, default=None,
                        help='take the reference from a logged eval_rollout '
                             'npz instead of the dataset')
    parser.add_argument('--ref_episode', type=int, default=0,
                        help='with --ref_npz: index into the ep_* arrays, or '
                             'the per-task episode when --ref_task is given')
    parser.add_argument('--max_steps', type=int, default=0,
                        help='truncate the reference to its first n steps '
                             '(0 = full length, <= max_ep_len)')
    # RTG (pdt only)
    parser.add_argument('--rtg_mode', type=str, default='ref',
                        choices=['ref', 'const', 'task'],
                        help="ref = reference task's target decremented by the "
                             'reference rewards (identical for every prompt); '
                             'const = --rtg_target start; task = evaluated '
                             "task's own target (eval_rollout.py; leaky)")
    parser.add_argument('--rtg_target', type=float, default=None)
    parser.add_argument('--rtg_scale', type=float, default=None)
    # dpt only
    parser.add_argument('--context_len', type=int, default=0,
                        help='dpt few_shot: keep only the first n context '
                             'transitions (0 = full H), as eval_rollout_dpt.py')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--device', type=str, default='cpu')
    parser.add_argument('--torch_threads', type=int, default=0,
                        help='torch.set_num_threads (0 = torch default)')
    main(parser.parse_args())

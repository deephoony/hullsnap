# Rollout logger for mini-DPT checkpoints (D4 second
# sequence-model column). Sibling of eval_rollout.py (Prompt-DT) and
# the Meta-DT logger (not in this repository); emits the SAME npz schema so the unchanged
# D3 toolchain (invert_actions.py, probe_rollout.py) consumes it directly.
#
# Protocols:
#   few_shot     PRIMARY. Fixed offline in-context dataset of H=100 iid
#                transitions of the evaluation task, drawn once with
#                RandomState(977000 + tid) - dpt_common.build_eval_context,
#                bit-identical to the in-training eval context. Constant for
#                the whole episode and across seeds/iterations.
#   self_context SECONDARY (zero-shot-ish). Context starts EMPTY and is filled
#                with the agent's own (s, a, s', r); sliding window of the most
#                recent H transitions; reset every episode.
#
# WHERE THE HIDDEN STATES ARE READ (architecture note - the DPT context-token
# geometry differs from Prompt-DT's):
#   Prompt-DT interleaves (R, s, a) tokens of ONE ordered trajectory and the
#   action is predicted from the current s_t token, so "residual stream at the
#   current state token" is unambiguous. mini-DPT instead lays out
#       position 0     = query token   (s_t ; 0 ; 0 ; 0)
#       positions 1..H = context tokens (s_j ; a_j ; s'_j ; r_j), UNORDERED
#   and, under the causal mask, reads the action off the LAST position. Two
#   distinct streams are therefore logged:
#     'hidden'       (N, n_layer+1, d) residual stream at the LAST token = the
#                    PREDICTION SITE. Deep layers here are the analogue of
#                    Prompt-DT's s_t token: the only place where query and
#                    context have been mixed. Headline probe input.
#                    Its layer 0 is NOT a state embedding - it is the
#                    post-embed_ln embedding of the last CONTEXT transition
#                    (few_shot: constant per task; a direct audit of "does the
#                    in-context dataset carry theta at all").
#     'hidden_query' (N, n_layer+1, d) residual stream at position 0. Under the
#                    causal mask position 0 attends only to itself, so this is
#                    a pure function of s_t at EVERY layer; its layer 0 is the
#                    exact analogue of Prompt-DT's layer-0 input baseline
#                    (state embedding only). Computed post hoc with an
#                    empty-context forward pass, which is provably identical to
#                    position 0 of the full forward (causal mask).
#
# Also recorded (sidecar + npz): a MODEL-FREE audit of the few-shot context -
# the mean achieved velocity (raw obs index 8) of the H context transitions per
# task. If that tracks theta beyond the hull while theta_hat does not, the
# information was present in the context and the model discarded it.
#
# MW success rates: opt-in --log_success mirrors
# eval_rollout.py - per-timestep info['success'] into npz key 'success' (N,),
# any-time episode success into 'ep_success' (n_ep,), per-task rates in the
# sidecar ('per_task_success_rate'). Default off, outputs unchanged.
#
# Outputs under <out_root>/<family>/rollouts_<run_name>/:
#   rollout_<mode>.npz / .json   eval_rollout.py schema (+ 'hidden_query')
#   qtok_<mode>.npz              same schema with hidden := hidden_query, so
#                                probe_rollout.py can be run on the query-token
#                                stream without modification (the 'rollout_*'
#                                glob of invert_actions.py does NOT match it)
#
# Run (MuJoCo 2.1 and mujoco-py set up):
#   LD_LIBRARY_PATH=$HOME/.mujoco/mujoco210/bin:/usr/lib/nvidia \
#   MUJOCO_PY_MUJOCO_PATH=$HOME/.mujoco/mujoco210 \
#   python scripts/eval_rollout_dpt.py \
#       --ckpt .../dpt_seed0/model_final.pt --family cheetah-vel-custom \
#       --episodes 5 --log_hidden --device cuda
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

from hullsnap.dpt_common import (  # noqa: E402
    DPTFamilyData, evaluate_episode_dpt, eval_context_to, load_dpt_checkpoint,
    load_manifest_splits, load_meta)
from hullsnap.dt_common import subsample_tasks, thetas_from_manifest  # noqa: E402

MODES = ('few_shot', 'self_context')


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


def default_run_name(ckpt_path, it):
    run_dir = os.path.basename(os.path.dirname(os.path.abspath(ckpt_path)))
    return f'{run_dir}_iter{it}'


@torch.no_grad()
def query_token_stream(model, raw_states, state_mean, state_std, device,
                       chunk=2048):
    """(N, n_layer+1, d) residual stream at the QUERY token (position 0).

    Position 0 attends only to itself under the causal mask, so its per-layer
    representation is a pure function of the (normalized) query state and is
    identical whether or not context tokens follow. Computing it with an EMPTY
    context is therefore exact, and batchable."""
    norm = (raw_states.astype(np.float32) - state_mean) / state_std
    out = []
    for i in range(0, len(norm), chunk):
        q = torch.from_numpy(norm[i:i + chunk]).to(device)
        _, hs = model(q, None, None, None, None, return_hidden_states=True)
        out.append(torch.stack([h[:, 0] for h in hs], dim=1
                               ).detach().cpu().numpy().astype(np.float32))
    return np.concatenate(out, axis=0)


def context_velocity_audit(data, tids, vel_idx):
    """Model-free check that the few-shot context carries theta: mean raw
    obs[vel_idx] over the H context transitions of each task (states are
    stored normalized, so they are de-normalized here)."""
    out = {}
    for tid in tids:
        ctx = data.build_eval_context(tid)
        s = ctx['context_states'][0].numpy()
        sn = ctx['context_next_states'][0].numpy()
        raw_s = s * data.state_std + data.state_mean
        raw_sn = sn * data.state_std + data.state_mean
        out[int(tid)] = {
            'ctx_vel_mean': float(raw_s[:, vel_idx].mean()),
            'ctx_next_vel_mean': float(raw_sn[:, vel_idx].mean()),
            # de-scaled back to env units so the number is comparable across
            # --reward_norm settings
            'ctx_reward_mean': float(
                ctx['context_rewards'][0].numpy().mean() * data.reward_scale),
        }
    return out


def main(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device
                          if ('cuda' not in args.device
                              or torch.cuda.is_available()) else 'cpu')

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
              f'rolling out on {args.family!r}')
    H = int(ckpt_args['context_horizon'])
    # the context-reward divisor is taken from the CHECKPOINT, never recomputed:
    # pre-D5 checkpoints carry no key and fall back to 1.0 = raw, so the
    # cheetah-vel-custom D4 artifacts replay bit-identically.
    reward_scale = float(ckpt_args.get('reward_scale') or 1.0)
    data = DPTFamilyData(args.data_dir, args.family, meta, splits,
                         context_horizon=H,
                         max_trajs_per_task=ckpt_args.get('max_trajs_per_task', 0),
                         reward_scale=reward_scale)
    print(f'loaded {args.ckpt} (iter {it}); H={H} '
          f'{ckpt_args["n_layer"]}L/{ckpt_args["n_head"]}H/'
          f'{ckpt_args["embed_dim"]}d')

    eval_task_ids = resolve_tasks(args, splits)
    all_tids = sorted({t for v in eval_task_ids.values() for t in v})
    modes = [m.strip() for m in args.modes.split(',') if m.strip()]
    for m in modes:
        if m not in MODES:
            raise ValueError(f'unknown mode {m!r}, have {MODES}')

    from hullsnap.envs import make_env

    thetas = thetas_from_manifest(manifest)
    out_dir = os.path.join(args.out_root, args.family,
                           f'rollouts_{args.run_name or default_run_name(args.ckpt, it)}')
    os.makedirs(out_dir, exist_ok=True)

    ctx_audit = None
    if args.family == 'cheetah-vel-custom' and 'few_shot' in modes:
        ctx_audit = context_velocity_audit(data, all_tids, args.vel_obs_index)

    for mode in modes:
        rows = {k: [] for k in ('task_id', 'split', 'episode', 't',
                                'states', 'actions', 'rewards')}
        hidden_rows = [] if args.log_hidden else None
        success_rows = [] if args.log_success else None
        ep_rows = {k: [] for k in ('task_id', 'split', 'episode', 'return',
                                   'length')}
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
                    f'env obs dim {env.observation_space.shape[0]} != meta ' \
                    f'{data.obs_dim}'
                context = None
                if mode == 'few_shot':
                    context = eval_context_to(
                        data.build_eval_context(tid), device)
                    if args.context_len:
                        # matched-token-budget control vs Prompt-DT's 5-step
                        # prompt: keep the first n context transitions. All
                        # prefix positions 0..H were supervised in training
                        # (a deliberate deviation from the reference), so a
                        # short context is in-distribution for the model.
                        context = {k: v[:, :args.context_len]
                                   for k, v in context.items()}
                rets = []
                sucs = []
                for ep in range(args.episodes):
                    ret, length, traj = evaluate_episode_dpt(
                        env, data.obs_dim, data.act_dim, model,
                        max_ep_len=data.max_ep_len,
                        state_mean=data.state_mean, state_std=data.state_std,
                        device=device, context=context,
                        self_context=(mode == 'self_context'),
                        collect=True, collect_hidden=args.log_hidden,
                        reward_scale=reward_scale,
                        collect_success=args.log_success)
                    for k in ('states', 'actions', 'rewards'):
                        assert np.isfinite(traj[k]).all(), \
                            f'non-finite {k}, task {tid}'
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
                    rets.append(ret)
                per_task_return[tid] = float(np.mean(rets))
                suc_msg = ''
                if per_task_success is not None:
                    per_task_success[tid] = float(np.mean(sucs))
                    suc_msg = f', success {per_task_success[tid]:.2f}'
                print(f'[{mode}][{split}] task {tid}: mean return '
                      f'{per_task_return[tid]:.2f}{suc_msg} over '
                      f'{args.episodes} eps ({time.time() - start:.0f}s)',
                      flush=True)

        states = np.concatenate(rows['states'], axis=0)
        extra = {}
        if hidden_rows is not None:
            extra['hidden'] = np.concatenate(hidden_rows, axis=0)
            extra['hidden_query'] = query_token_stream(
                model, states, data.state_mean, data.state_std, device)
            assert extra['hidden'].shape == extra['hidden_query'].shape, \
                'readout/query hidden shape mismatch'
        if success_rows is not None:
            # (N,) per-timestep info['success'] + (n_ep,) any-time episode
            # success (same npz keys as eval_rollout.py --log_success)
            extra['success'] = np.concatenate(success_rows)
            extra['ep_success'] = np.asarray(ep_rows['success'], dtype=np.float64)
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
            theta=thetas,
        )
        stem = os.path.join(out_dir, f'rollout_{mode}')
        np.savez_compressed(stem + '.npz', **extra, **payload)
        if hidden_rows is not None:
            # query-token view for probe_rollout.py (layer-0 = the Prompt-DT
            # equivalent state-embedding input baseline)
            q = dict(payload)
            q['hidden'] = extra['hidden_query']
            np.savez_compressed(os.path.join(out_dir, f'qtok_{mode}.npz'), **q)
        n_steps = int(len(payload['t']))
        sidecar = {
            'family': args.family, 'arch': 'mini_dpt',
            'ckpt': os.path.abspath(args.ckpt), 'ckpt_iter': it,
            'protocol': mode,
            'context_horizon': H,
            'reward_norm': ckpt_args.get('reward_norm', 'raw'),
            'reward_scale': reward_scale,
            'context_len_used': (args.context_len if
                                 (mode == 'few_shot' and args.context_len)
                                 else H if mode == 'few_shot' else 'sliding'),
            'eval_context_base_seed': 977000 if mode == 'few_shot' else None,
            'seed': args.seed, 'episodes': args.episodes,
            'eval_task_ids': eval_task_ids,
            'log_hidden': bool(args.log_hidden),
            'hidden_layers': (int(extra['hidden'].shape[1])
                              if hidden_rows is not None else None),
            'hidden_readout_position': 'last token (query + full context)',
            'hidden_query_position': 'token 0 (query only; causal-mask exact)',
            'log_success': bool(args.log_success),
            'n_steps': n_steps,
            'per_task_return_mean': per_task_return,
            'per_task_success_rate': per_task_success,
            'context_velocity_audit': ctx_audit if mode == 'few_shot' else None,
            'wall_time_s': time.time() - start,
        }
        with open(stem + '.json', 'w') as f:
            json.dump(sidecar, f, indent=2)
        print(f'wrote {stem}.npz ({n_steps} timesteps, '
              f'{len(ep_rows["task_id"])} episodes) + sidecar', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ckpt', type=str, required=True)
    parser.add_argument('--family', type=str, default='cheetah-vel-custom')
    parser.add_argument('--data_dir', type=str,
                        default=os.environ.get('HULLSNAP_DATASETS', 'data'))
    parser.add_argument('--out_root', type=str,
                        default=os.environ.get('HULLSNAP_RESULTS', 'results'))
    parser.add_argument('--run_name', type=str, default=None)
    parser.add_argument('--modes', type=str, default='few_shot,self_context')
    parser.add_argument('--splits', type=str, default='train,moderate,extreme')
    parser.add_argument('--tasks', type=str, default=None)
    parser.add_argument('--tasks_per_split', type=int, default=0)
    parser.add_argument('--episodes', type=int, default=5)
    parser.add_argument('--log_hidden', action='store_true', default=False)
    parser.add_argument('--log_success', action='store_true', default=False,
                        help='opt-in (MW): also log per-timestep '
                             'info["success"] (npz keys "success" (N,) and '
                             '"ep_success" (n_ep,), episode success = max '
                             'over timesteps) + per-task rates in the sidecar; '
                             'same field names as eval_rollout.py')
    parser.add_argument('--context_len', type=int, default=0,
                        help='few_shot only: truncate the fixed offline '
                             'context to the first n transitions (0 = full H). '
                             'Used for the matched-token-budget control '
                             'against the 5-step Prompt-DT prompt.')
    parser.add_argument('--vel_obs_index', type=int, default=8)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--device', type=str, default='cuda')
    main(parser.parse_args())

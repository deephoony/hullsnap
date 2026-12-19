# Prompt-DT trainer on the HULLSNAP converted offline suite.
# Forked from pdt_main.py of the Prompt-DT release (batch/prompt construction,
# eval rollout loop) with a leaner single-step trainer. Data format:
# task{i}.pkl + manifest.json + meta.json + prompt_task{i}.pkl per family.
#
# Task P refactor: the data/batching utilities (_pick,
# discount_cumsum, load_manifest_splits, load_meta, FamilyData,
# subsample_tasks) and the model builder moved verbatim to
# hullsnap/dt_common.py so probe_theta.py shares them; behavior unchanged.
import sys

import argparse
import json
import os
import pickle
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

HULLSNAP_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if HULLSNAP_ROOT not in sys.path:
    sys.path.insert(0, HULLSNAP_ROOT)


from hullsnap.dt_common import (  # noqa: E402  (moved out in Task P refactor)
    FamilyData, build_unified_dt, discount_cumsum, load_manifest_splits,
    load_meta, subsample_tasks)
# Task I refactor: evaluate_episode_rtg moved verbatim to
# hullsnap/rollout.py so eval_rollout.py logs rollouts through the exact
# trainer eval code path; behavior unchanged (collect defaults to False).
from hullsnap.rollout import evaluate_episode_rtg  # noqa: E402


def evaluate_splits(model, data, args, env_cache, eval_task_ids, device, iter_num):
    from hullsnap.envs import make_env
    results = {}
    for split, tids in eval_task_ids.items():
        per_task = {}
        per_task_z = {} if getattr(model, 'mode', '') == 'context_z' else None
        for tid in tids:
            if tid not in env_cache:
                env = make_env(data.family, tid)
                env.seed(args.seed * 1000 + tid)
                assert env.observation_space.shape[0] == data.obs_dim, \
                    f'env obs dim {env.observation_space.shape[0]} != meta {data.obs_dim}'
                env_cache[tid] = env
            env = env_cache[tid]
            prompt = data.eval_prompt(tid, device)
            target = data.rtg_target_for(tid, args.rtg_target,
                                         getattr(args, 'rtg_target_mult', 1.0))
            if per_task_z is not None:
                # z-probe hook (fix arm): the code z of the eval prompt, a pure
                # function of the prompt (constant over the rollout), logged
                # per task into the eval record
                with torch.no_grad():
                    z = model.encode_prompt(prompt)
                per_task_z[tid] = [float(v) for v in
                                   z[0].detach().cpu().numpy()]
            rets = []
            for _ in range(args.eval_episodes):
                ret, length = evaluate_episode_rtg(
                    env, data.obs_dim, data.act_dim, model,
                    max_ep_len=data.max_ep_len, scale=data.rtg_scale,
                    state_mean=data.state_mean, state_std=data.state_std,
                    device=device, target_return=target, prompt=prompt)
                rets.append(ret)
            per_task[tid] = float(np.mean(rets))
        results[split] = {
            'return_mean': float(np.mean(list(per_task.values()))),
            'return_std': float(np.std(list(per_task.values()))),
            'per_task': per_task,
        }
        if per_task_z is not None:
            results[split]['z_per_task'] = per_task_z
        print(f'iter {iter_num} [{split}] mean return {results[split]["return_mean"]:.2f} '
              f'over {len(tids)} tasks x {args.eval_episodes} episodes')
    return results


def train_step(model, optimizer, scheduler, data, args, device):
    prompt, batch = data.sample_batch(args.batch_size, device,
                                      stochastic_prompt=not args.best_prompt)
    states, actions, rewards, dones, rtg, timesteps, attention_mask = batch
    if args.no_prompt:
        prompt = None
    action_target = torch.clone(actions)

    state_preds, action_preds, reward_preds = model.forward(
        states, actions, rewards, rtg[:, :-1], timesteps,
        attention_mask=attention_mask, prompt=prompt)

    act_dim = action_preds.shape[2]
    action_preds = action_preds.reshape(-1, act_dim)[attention_mask.reshape(-1) > 0]
    action_target = action_target.reshape(-1, act_dim)[attention_mask.reshape(-1) > 0]
    loss = F.mse_loss(action_preds, action_target)

    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), .25)
    optimizer.step()
    if scheduler is not None:
        scheduler.step()
    return loss.detach().cpu().item()


def save_checkpoint(model, args, iter_num, run_dir, name):
    path = os.path.join(run_dir, name)
    torch.save({'model': model.state_dict(), 'iter': iter_num, 'args': vars(args)}, path)
    print(f'checkpoint saved to {path}')


def main(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if 'cuda' in args.device and not torch.cuda.is_available():
        print('cuda unavailable, falling back to cpu')
        args.device = 'cpu'
    device = torch.device(args.device)

    fam_dir = os.path.join(args.data_dir, args.family)
    with open(os.path.join(fam_dir, 'manifest.json')) as f:
        manifest = json.load(f)
    with open(os.path.join(fam_dir, 'meta.json')) as f:
        meta = load_meta(json.load(f))
    splits = load_manifest_splits(manifest)

    if args.rtg_scale is not None:
        rtg_scale = float(args.rtg_scale)
    elif meta['rtg_scale'] is not None:
        rtg_scale = float(meta['rtg_scale'])
    else:
        raise ValueError('no rtg scale in meta.json; pass --rtg_scale')

    data = FamilyData(args.data_dir, args.family, meta, splits,
                      K=args.K, prompt_length=args.prompt_length,
                      rtg_scale=rtg_scale, max_trajs_per_task=args.max_trajs_per_task,
                      prompt_mode=args.prompt_mode)
    data.load_train_tasks()

    eval_task_ids = {
        split: subsample_tasks(splits[split], args.eval_tasks_per_split)
        for split in ('train', 'moderate', 'extreme')
    }
    if args.prompt_mode == 'iid':
        # D5: no prompt bank in iid mode (prompts come from task{i}.pkl). Build
        # the deterministic eval prompts up front so a missing/ill-formed
        # held-out task file fails at startup, not 10k iters in; each held-out
        # task is flattened once and freed again (see iid_eval_prompt_row).
        t0 = time.time()
        for tid in sorted(set(eval_task_ids['train'])
                          | set(eval_task_ids['moderate'])
                          | set(eval_task_ids['extreme'])):
            data.iid_eval_prompt_row(tid)
        print(f'{data.family}: built {len(data._iid_eval_prompt)} deterministic '
              f'iid eval prompts (prompt_length={data.prompt_length}) '
              f'in {time.time() - t0:.0f}s')
    else:
        data.load_prompt_bank(sorted(set(splits['train'])
                                     | set(eval_task_ids['moderate'])
                                     | set(eval_task_ids['extreme'])))

    model = build_unified_dt(vars(args), data.obs_dim, data.act_dim,
                             data.max_ep_len, state_mean=data.state_mean,
                             state_std=data.state_std).to(device=device)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda steps: min((steps + 1) / args.warmup_steps, 1))

    # rtg sweep: --run_name overrides the default pdt_seed{N}
    # leaf so multiple same-seed configs do not collide under one out_dir.
    # fix arm: context_z default leaf carries the encoder kind.
    # D5: iid prompt composition gets its own default leaf.
    if args.run_name:
        run_name = args.run_name
    elif args.mode == 'context_z':
        run_name = f'ctxz_{args.context_encoder}_seed{args.seed}'
    elif args.prompt_mode == 'iid':
        run_name = f'pdtiid_seed{args.seed}'
    else:
        run_name = f'pdt_seed{args.seed}'
    run_dir = os.path.join(args.out_dir, args.family, run_name)
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, 'config.json'), 'w') as f:
        json.dump({**vars(args), 'rtg_scale_resolved': rtg_scale,
                   'eval_task_ids': eval_task_ids}, f, indent=2)
    log_path = os.path.join(run_dir, 'log.jsonl')
    log_f = open(log_path, 'a')

    env_cache = {}
    losses = []
    start = time.time()
    for it in range(1, args.max_iters + 1):
        loss = train_step(model, optimizer, scheduler, data, args, device)
        losses.append(loss)

        if it % args.log_interval == 0:
            rec = {'type': 'train', 'iter': it,
                   'train_loss_mean': float(np.mean(losses)),
                   'train_loss_std': float(np.std(losses)),
                   'lr': optimizer.param_groups[0]['lr'],
                   'wall_time': time.time() - start}
            print(f'iter {it} loss {rec["train_loss_mean"]:.5f} lr {rec["lr"]:.2e} '
                  f'({rec["wall_time"]:.0f}s)')
            log_f.write(json.dumps(rec) + '\n')
            log_f.flush()
            losses = []

        if it % args.eval_interval == 0:
            results = evaluate_splits(model, data, args, env_cache,
                                      eval_task_ids, device, it)
            rec = {'type': 'eval', 'iter': it, 'wall_time': time.time() - start}
            for split, r in results.items():
                rec[split] = r
            log_f.write(json.dumps(rec) + '\n')
            log_f.flush()
            model.train()

        if it % args.save_interval == 0:
            save_checkpoint(model, args, it, run_dir, f'model_iter{it}.pt')

    save_checkpoint(model, args, args.max_iters, run_dir, 'model_final.pt')
    log_f.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--family', type=str, required=True,
                        help='any family dir under --data_dir with a manifest.json; '
                             'env support is validated by hullsnap.envs.make_env')
    parser.add_argument('--data_dir', type=str, default=os.environ.get('HULLSNAP_DATASETS', 'data'))
    parser.add_argument('--out_dir', type=str, default=os.environ.get('HULLSNAP_RESULTS', 'results'))
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--device', type=str, default='cuda')

    # fix arm: default prompt_attention is the
    # D0 control arm, bit-identical to the pre-fix trainer (parity-checked).
    # context_z masks the cross-episode attention and routes the prompt through
    # a code bottleneck z -> FiLM; --context_encoder picks arm B (gru) or arm C
    # (stats, the Thm-2 sufficient-statistics demo).
    parser.add_argument('--mode', type=str, default='prompt_attention',
                        choices=['prompt_attention', 'context_z'])
    parser.add_argument('--context_encoder', type=str, default='gru',
                        choices=['gru', 'stats'])
    parser.add_argument('--z_dim', type=int, default=8)
    parser.add_argument('--context_hidden', type=int, default=64)

    # D5: prompt COMPOSITION knob.
    # 'traj' (default) = the D0/D3/D4 prompt, a contiguous prompt_length-step
    # tail of one deterministic-expert trajectory. 'iid' = prompt_length
    # transitions sampled i.i.d. from the task's whole offline dataset, i.e.
    # the mini-DPT context distribution in the Prompt-DT prompt format. This is
    # the control that separates context COMPOSITION from ARCHITECTURE in the
    # D4 mini-DPT vs Prompt-DT comparison.
    parser.add_argument('--prompt_mode', type=str, default='traj',
                        choices=['traj', 'iid'])
    parser.add_argument('--K', type=int, default=20)
    parser.add_argument('--prompt_length', type=int, default=5)
    parser.add_argument('--embed_dim', type=int, default=128)
    parser.add_argument('--n_layer', type=int, default=3)
    parser.add_argument('--n_head', type=int, default=1)
    parser.add_argument('--activation_function', type=str, default='relu')
    parser.add_argument('--dropout', type=float, default=0.1)

    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--learning_rate', '-lr', type=float, default=1e-4)
    parser.add_argument('--weight_decay', '-wd', type=float, default=1e-4)
    parser.add_argument('--warmup_steps', type=int, default=10000)
    parser.add_argument('--max_iters', type=int, default=100000)
    parser.add_argument('--max_trajs_per_task', type=int, default=0)

    parser.add_argument('--rtg_target', type=float, default=None)
    # sign-safe ambition multiplier on the per-task target (see
    # FamilyData.rtg_target_for): 1.1 moves a negative expert return 10%
    # toward 0. Default 1.0 = exact per-task expert target (old behavior).
    parser.add_argument('--rtg_target_mult', type=float, default=1.0)
    parser.add_argument('--rtg_scale', type=float, default=None)
    parser.add_argument('--run_name', type=str, default=None)
    parser.add_argument('--no_prompt', action='store_true', default=False)
    parser.add_argument('--best_prompt', action='store_true', default=False)

    parser.add_argument('--log_interval', type=int, default=500)
    parser.add_argument('--eval_interval', type=int, default=10000)
    parser.add_argument('--save_interval', type=int, default=10000)
    parser.add_argument('--eval_episodes', type=int, default=5)
    parser.add_argument('--eval_tasks_per_split', type=int, default=0)

    parser.add_argument('--smoke', action='store_true', default=False)

    args = parser.parse_args()
    if args.smoke:
        args.max_iters = 5000
        args.eval_interval = 2500
        args.eval_episodes = 2
        if args.eval_tasks_per_split == 0:
            args.eval_tasks_per_split = 4
    main(args)

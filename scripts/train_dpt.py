# mini-DPT trainer on the HULLSNAP converted offline suite.
# Same conventions as train_pdt.py: manifest.json splits, meta.json train-task
# normalization, config.json + log.jsonl in the run dir, checkpoint every
# save_interval (10k) iters as {'model','iter','args'}, --smoke flag.
#
# Recipe (DPT, Lee et al. 2023, adapted offline): supervised pretraining of
# p(a* | s_query, D_context) on train tasks - query states sampled uniformly
# from the task's offline data (all snapshots mixed), optimal-action labels
# relabeled by the per-task SAC expert actors (hullsnap/experts.py), context =
# H (s, a, r, s') transitions sampled iid from the SAME task's offline data.
# Loss = MSE at ALL prefix positions 0..H (the causal mask makes position j a
# j-transition-context prediction; position 0 = empty context, trained so the
# self-collected rollout mode has a sane start - deviation from the vendor
# reference, which trains positions 1..H only).
#
# Eval (in-training): greedy rollouts on train/moderate/extreme tasks with the
# FIXED offline few-shot context of dpt_common.build_eval_context (primary
# protocol, matches the training context distribution). The zero-shot-ish
# self-collected-context protocol (--self_eval_episodes > 0) starts from an
# empty context and feeds the model its own transitions (sliding window);
# logged as '<split>_self' records.
import sys

import argparse
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

HULLSNAP_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if HULLSNAP_ROOT not in sys.path:
    sys.path.insert(0, HULLSNAP_ROOT)

from hullsnap.dt_common import subsample_tasks  # noqa: E402
from hullsnap.dpt_common import (  # noqa: E402
    REWARD_NORM_MODES, DPTFamilyData, build_mini_dpt, evaluate_episode_dpt,
    load_manifest_splits, load_meta, resolve_reward_scale)


def evaluate_splits(model, data, args, env_cache, eval_task_ids, device,
                    iter_num, self_episodes=0):
    from hullsnap.envs import make_env
    results = {}
    for split, tids in eval_task_ids.items():
        per_task = {}
        per_task_self = {} if self_episodes > 0 else None
        for tid in tids:
            if tid not in env_cache:
                env = make_env(data.family, tid)
                env.seed(args.seed * 1000 + tid)
                assert env.observation_space.shape[0] == data.obs_dim, \
                    f'env obs dim {env.observation_space.shape[0]} != meta {data.obs_dim}'
                env_cache[tid] = env
            env = env_cache[tid]
            context = data.build_eval_context(tid)
            rets = []
            for _ in range(args.eval_episodes):
                ret, length = evaluate_episode_dpt(
                    env, data.obs_dim, data.act_dim, model,
                    max_ep_len=data.max_ep_len, state_mean=data.state_mean,
                    state_std=data.state_std, device=device, context=context,
                    reward_scale=data.reward_scale)
                rets.append(ret)
            per_task[tid] = float(np.mean(rets))
            if per_task_self is not None:
                rets_self = []
                for _ in range(self_episodes):
                    ret, length = evaluate_episode_dpt(
                        env, data.obs_dim, data.act_dim, model,
                        max_ep_len=data.max_ep_len, state_mean=data.state_mean,
                        state_std=data.state_std, device=device,
                        self_context=True, reward_scale=data.reward_scale)
                    rets_self.append(ret)
                per_task_self[tid] = float(np.mean(rets_self))
        results[split] = {
            'return_mean': float(np.mean(list(per_task.values()))),
            'return_std': float(np.std(list(per_task.values()))),
            'per_task': per_task,
        }
        print(f'iter {iter_num} [{split}] mean return '
              f'{results[split]["return_mean"]:.2f} '
              f'over {len(tids)} tasks x {args.eval_episodes} episodes')
        if per_task_self is not None:
            results[split + '_self'] = {
                'return_mean': float(np.mean(list(per_task_self.values()))),
                'return_std': float(np.std(list(per_task_self.values()))),
                'per_task': per_task_self,
            }
            print(f'iter {iter_num} [{split}_self] mean return '
                  f'{results[split + "_self"]["return_mean"]:.2f} '
                  f'over {len(tids)} tasks x {self_episodes} episodes')
    return results


def train_step(model, optimizer, scheduler, data, args, device):
    batch = data.sample_batch(args.batch_size, device)
    preds = model(batch['query_states'], batch['context_states'],
                  batch['context_actions'], batch['context_next_states'],
                  batch['context_rewards'])  # (B, 1 + H, A)
    target = batch['optimal_actions'][:, None, :].expand_as(preds)
    loss = F.mse_loss(preds, target)

    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), .25)
    optimizer.step()
    if scheduler is not None:
        scheduler.step()
    return loss.detach().cpu().item()


def save_checkpoint(model, args, iter_num, run_dir, name):
    path = os.path.join(run_dir, name)
    torch.save({'model': model.state_dict(), 'iter': iter_num,
                'args': vars(args)}, path)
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

    # context-reward scaling (dpt_common: global, scale-only, train-task
    # fitted). --reward_norm raw (default) => scale 1.0 => bit-identical to the
    # pre-D5 path, so every cheetah-vel-custom default run is unchanged.
    reward_scale, reward_stats = resolve_reward_scale(
        args.reward_norm, args.data_dir, args.family, splits['train'])
    if args.reward_scale is not None:
        reward_scale = float(args.reward_scale)   # explicit override wins
    args.reward_scale = float(reward_scale)
    args.reward_stats = reward_stats
    print(f'context reward: mode={args.reward_norm} scale={reward_scale:.6f}'
          + (f' (train-pooled rms over {reward_stats["n"]} rewards, '
             f'mean {reward_stats["mean"]:.4f}, min {reward_stats["min"]:.3f})'
             if reward_stats else ' (raw)'))

    data = DPTFamilyData(args.data_dir, args.family, meta, splits,
                         context_horizon=args.context_horizon,
                         max_trajs_per_task=args.max_trajs_per_task,
                         reward_scale=reward_scale)
    relabel_stats = data.load_train_tasks(
        device=args.device, relabel_cache=not args.no_relabel_cache)

    eval_task_ids = {
        split: subsample_tasks(splits[split], args.eval_tasks_per_split)
        for split in ('train', 'moderate', 'extreme')
    }
    for tids in eval_task_ids.values():
        for tid in tids:
            data.build_eval_context(tid)

    model = build_mini_dpt(vars(args), data.obs_dim, data.act_dim
                           ).to(device=device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f'MiniDPT: {n_params} params, context H={args.context_horizon}, '
          f'{args.n_layer}L/{args.n_head}H/{args.embed_dim}d')

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate,
        weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda steps: min((steps + 1) / args.warmup_steps, 1))

    run_name = args.run_name if args.run_name else f'dpt_seed{args.seed}'
    run_dir = os.path.join(args.out_dir, args.family, run_name)
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, 'config.json'), 'w') as f:
        json.dump({**vars(args), 'n_params': n_params,
                   'eval_task_ids': eval_task_ids}, f, indent=2)
    log_path = os.path.join(run_dir, 'log.jsonl')
    log_f = open(log_path, 'a')
    log_f.write(json.dumps(relabel_stats) + '\n')
    log_f.flush()

    env_cache = {}
    losses = []
    start = time.time()
    for it in range(1, args.max_iters + 1):
        model.train()
        loss = train_step(model, optimizer, scheduler, data, args, device)
        losses.append(loss)

        if it % args.log_interval == 0:
            rec = {'type': 'train', 'iter': it,
                   'train_loss_mean': float(np.mean(losses)),
                   'train_loss_std': float(np.std(losses)),
                   'lr': optimizer.param_groups[0]['lr'],
                   'wall_time': time.time() - start}
            print(f'iter {it} loss {rec["train_loss_mean"]:.5f} '
                  f'lr {rec["lr"]:.2e} ({rec["wall_time"]:.0f}s)')
            log_f.write(json.dumps(rec) + '\n')
            log_f.flush()
            losses = []

        if it % args.eval_interval == 0:
            self_eps = args.self_eval_episodes
            if args.self_eval_final_only and it != args.max_iters:
                self_eps = 0
            results = evaluate_splits(model, data, args, env_cache,
                                      eval_task_ids, device, it,
                                      self_episodes=self_eps)
            rec = {'type': 'eval', 'iter': it, 'wall_time': time.time() - start}
            for split, r in results.items():
                rec[split] = r
            log_f.write(json.dumps(rec) + '\n')
            log_f.flush()

        if it % args.save_interval == 0:
            save_checkpoint(model, args, it, run_dir, f'model_iter{it}.pt')

    save_checkpoint(model, args, args.max_iters, run_dir, 'model_final.pt')
    log_f.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--family', type=str, required=True,
                        help='any family dir under --data_dir with a '
                             'manifest.json AND an entry in '
                             'hullsnap.experts.ACTOR_STEPS (expert relabel)')
    parser.add_argument('--data_dir', type=str,
                        default=os.environ.get('HULLSNAP_DATASETS', 'data'))
    parser.add_argument('--out_dir', type=str,
                        default=os.environ.get('HULLSNAP_RESULTS', 'results'))
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--device', type=str, default='cuda')

    parser.add_argument('--context_horizon', type=int, default=100,
                        help='H = number of in-context transitions per sample')
    parser.add_argument('--embed_dim', type=int, default=128)
    parser.add_argument('--n_layer', type=int, default=4)
    parser.add_argument('--n_head', type=int, default=1)
    parser.add_argument('--activation_function', type=str, default='relu')
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--action_tanh', action='store_true', default=False,
                        help='tanh on the action head (default: plain Linear, '
                             'per the mini-DPT spec)')

    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--learning_rate', '-lr', type=float, default=1e-4)
    parser.add_argument('--weight_decay', '-wd', type=float, default=1e-4)
    parser.add_argument('--warmup_steps', type=int, default=10000)
    parser.add_argument('--max_iters', type=int, default=100000)
    parser.add_argument('--max_trajs_per_task', type=int, default=0)
    parser.add_argument('--no_relabel_cache', action='store_true',
                        default=False,
                        help='recompute expert labels instead of using the '
                             '<family>/expert_relabel/ disk cache')

    parser.add_argument('--reward_norm', type=str, default='raw',
                        choices=list(REWARD_NORM_MODES),
                        help='how the CONTEXT reward channel is scaled before '
                             'it enters the transition token. raw (default, '
                             'the D4 cheetah-vel behaviour) = divide by 1; '
                             'unit_rms = divide by the pooled TRAIN-task '
                             'reward RMS so the channel matches the unit scale '
                             'of the z-scored state channels. Both are global, '
                             'scale-only (no mean shift: r=0 is the query '
                             'token pad code) and hence information-preserving '
                             'and exactly absorbable by embed_transition.')
    parser.add_argument('--reward_scale', type=float, default=None,
                        help='explicit override of the reward divisor; '
                             'overrides --reward_norm. Recorded in the ckpt '
                             'args so the eval scripts reproduce it exactly.')

    parser.add_argument('--run_name', type=str, default=None)

    parser.add_argument('--log_interval', type=int, default=500)
    parser.add_argument('--eval_interval', type=int, default=10000)
    parser.add_argument('--save_interval', type=int, default=10000)
    parser.add_argument('--eval_episodes', type=int, default=5)
    parser.add_argument('--eval_tasks_per_split', type=int, default=0)
    parser.add_argument('--self_eval_episodes', type=int, default=2,
                        help='episodes per task for the self-collected-'
                             'context (zero-shot-ish) protocol; 0 = off')
    parser.add_argument('--self_eval_final_only', action='store_true',
                        default=True,
                        help='run the self-context protocol only at the '
                             'final eval (default on; in-training evals use '
                             'the offline few-shot protocol only)')
    parser.add_argument('--self_eval_every', dest='self_eval_final_only',
                        action='store_false',
                        help='run the self-context protocol at every eval')

    parser.add_argument('--smoke', action='store_true', default=False)

    args = parser.parse_args()
    if args.smoke:
        args.max_iters = 5000
        args.eval_interval = 2500
        args.eval_episodes = 2
        args.self_eval_final_only = False
        if args.self_eval_episodes == 2:
            args.self_eval_episodes = 1
        if args.eval_tasks_per_split == 0:
            args.eval_tasks_per_split = 4
    main(args)

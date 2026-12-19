# Shared data-loading / expert-relabel / batching / rollout utilities for the
# HULLSNAP mini-DPT scripts (scripts/train_dpt.py, scripts/check_dpt_relabel.py,
# later probe scripts). Companion of dt_common.py (which serves the DT arms);
# reuses its manifest/meta helpers, adds the DPT-specific pieces:
#
#   DPTFamilyData        - flat per-task transition arrays from the converted
#                          task{i}.pkl format + expert-relabeled optimal-action
#                          labels + (query, context) batch sampling
#   evaluate_episode_dpt - greedy DPT rollout (offline few-shot context OR
#                          self-collected sliding-window context), with the
#                          same collect / collect_hidden logging conventions
#                          as hullsnap/rollout.py (per-timestep raw s_t, a_t,
#                          r_t for action-inversion; per-layer hidden states)
#   build_mini_dpt / load_dpt_checkpoint - single source of truth for the
#                          arch-hyperparameter -> constructor mapping, ckpt
#                          format {'model','iter','args'} as train_pdt.py
#
# Relabel machinery: optimal-action labels a*(s) come from
# the per-task SAC expert actors (hullsnap/experts.py, actor_step{S}.pkl,
# deterministic tanh(mu), RAW un-normalized observations). Labels are computed
# once per (family, task) on GPU and cached on disk under
# <data_dir>/<family>/expert_relabel/task{i}_actorstep{S}.npy so the 3-seed
# sequential chain pays the cost once. Cold/warm timing is returned to the
# trainer and logged to log.jsonl ({'type': 'relabel', ...}).
import os
import pickle
import time

import numpy as np
import torch

from hullsnap.dt_common import load_manifest_splits, load_meta  # noqa: F401

# eval contexts are drawn with a fixed per-task RandomState so every seed and
# every eval iteration sees the SAME offline few-shot context (analogous to
# the deterministic eval prompt of the Prompt-DT arm)
EVAL_CONTEXT_BASE_SEED = 977000

# --------------------------------------------------------------------------
# context-reward scaling
#
# The transition token is Linear([s ; a ; s' ; r]) -> LayerNorm, so the reward
# occupies ONE input channel next to 2*state_dim normalized state channels and
# act_dim channels in [-1, 1]. Its scale is therefore a conditioning choice:
# because the embedding is affine, any AFFINE reward map is exactly absorbable
# into the Linear's weight/bias and changes no information, only the channel's
# effective step size / initial influence.
#
# Two rules are hard constraints, not preferences:
#   (1) the map must be GLOBAL (one constant for the whole family, fitted on
#       train tasks only). Per-task standardization would delete exactly the
#       cross-task reward variation that identifies theta, i.e. it would
#       manufacture hull-snap.
#   (2) no mean shift. The query token pads (a, s', r) with ZEROS, so r = 0 is
#       the reserved "no transition here" code; centering the rewards would map
#       a typical reward onto that code and blur query vs context tokens. Every
#       reward in this suite is strictly negative, so pure scaling keeps the
#       sign channel intact as well.
# Hence: r -> r / c, c > 0. Modes:
#   'raw'       c = 1 (DEFAULT, bit-identical to the pre-D5 code path; this is
#               what the cheetah-vel-custom runs of D4 used).
#   'unit_rms'  c = RMS of the pooled TRAIN-task rewards, so the reward channel
#               enters at the same unit scale as the (z-scored) state channels.
REWARD_NORM_MODES = ('raw', 'unit_rms')


def compute_reward_stats(data_dir, family, train_tids, cache=True):
    """Pooled TRAIN-task reward statistics of a converted family.

    Deterministic (all trajectories of all train tasks, no subsampling) and
    cached at <data_dir>/<family>/reward_stats.json so the eval-side scripts
    never have to re-read 2.5 GB of pickles."""
    fam_dir = os.path.join(data_dir, family)
    path = os.path.join(fam_dir, 'reward_stats.json')
    tids = sorted(int(t) for t in train_tids)
    if cache and os.path.exists(path):
        import json
        with open(path) as f:
            st = json.load(f)
        if st.get('train_tasks') == tids:
            return st
    n = 0
    s1 = 0.0
    s2 = 0.0
    lo, hi = float('inf'), float('-inf')
    for tid in tids:
        with open(os.path.join(fam_dir, f'task{tid}.pkl'), 'rb') as f:
            trajs = pickle.load(f)
        r = np.concatenate([np.asarray(t['rewards'], dtype=np.float64)
                            for t in trajs])
        n += r.size
        s1 += float(r.sum())
        s2 += float((r ** 2).sum())
        lo = min(lo, float(r.min()))
        hi = max(hi, float(r.max()))
    mean = s1 / n
    rms = float(np.sqrt(s2 / n))
    st = {'family': family, 'train_tasks': tids, 'n': int(n),
          'mean': mean, 'rms': rms,
          'std': float(np.sqrt(max(s2 / n - mean * mean, 0.0))),
          'min': lo, 'max': hi}
    if cache:
        import json
        try:
            with open(path, 'w') as f:
                json.dump(st, f, indent=2)
        except OSError as e:      # read-only mirror: stats are still returned
            print(f'reward_stats cache not written ({e})')
    return st


def resolve_reward_scale(mode, data_dir, family, train_tids, cache=True):
    """(scale, stats-or-None) for a --reward_norm mode. scale is the positive
    constant the CONTEXT rewards are divided by before they enter the token."""
    if mode == 'raw':
        return 1.0, None
    if mode == 'unit_rms':
        st = compute_reward_stats(data_dir, family, train_tids, cache=cache)
        return float(st['rms']), st
    raise ValueError(f'unknown reward_norm {mode!r}, have {REWARD_NORM_MODES}')


class DPTFamilyData:
    """Per-family loader + sampler for mini-DPT supervised pretraining.

    Per task, trajectories from task{i}.pkl are concatenated into flat
    arrays; context transitions are sampled from `ctx_pool` = every flat
    index whose successor (index + 1) is the next step of the SAME
    trajectory (trajectory-final steps are excluded because the converted
    format stores no next_observations; s'_t := obs_{t+1})."""

    def __init__(self, data_dir, family, meta, splits, context_horizon,
                 max_trajs_per_task=0, reward_scale=1.0):
        self.dir = os.path.join(data_dir, family)
        # positive constant the context rewards are divided by; 1.0 keeps the
        # pre-D5 raw path bit-identical (the division is skipped entirely)
        self.reward_scale = float(reward_scale)
        assert self.reward_scale > 0, 'reward_scale must be positive'
        self.family = family
        self.meta = meta
        self.splits = splits
        self.H = context_horizon
        self.max_trajs_per_task = max_trajs_per_task
        self.state_mean = meta['state_mean']
        self.state_std = meta['state_std']
        self.obs_dim = meta['obs_dim']
        self.act_dim = meta['act_dim']
        self.max_ep_len = meta['max_ep_len']
        self.tasks = {}          # tid -> dict of flat arrays (train tasks)
        self.eval_contexts = {}  # tid -> dict of (1, H, .) torch cpu tensors
        self.relabel_stats = None

    # ------------------------------------------------------------------
    # loading + relabeling
    # ------------------------------------------------------------------

    def _flatten_task(self, tid, keep_raw_obs):
        with open(os.path.join(self.dir, f'task{tid}.pkl'), 'rb') as f:
            trajs = pickle.load(f)
        if self.max_trajs_per_task > 0:
            trajs = trajs[:self.max_trajs_per_task]
        obs, act, rew, pool = [], [], [], []
        base = 0
        for t in trajs:
            o = np.asarray(t['observations'], dtype=np.float32)
            a = np.asarray(t['actions'], dtype=np.float32)
            r = np.asarray(t['rewards'], dtype=np.float32)
            assert o.shape[1] == self.obs_dim and a.shape[1] == self.act_dim, \
                f'task{tid}: dims {o.shape[1]}/{a.shape[1]} != meta ' \
                f'{self.obs_dim}/{self.act_dim}'
            obs.append(o)
            act.append(a)
            rew.append(r)
            # valid context positions: all but the trajectory-final step
            pool.append(np.arange(base, base + len(o) - 1, dtype=np.int64))
            base += len(o)
        obs = np.concatenate(obs, axis=0)
        d = {
            'n': obs.shape[0],
            'norm_obs': ((obs - self.state_mean) / self.state_std
                         ).astype(np.float32),
            'act': np.concatenate(act, axis=0),
            'rew': np.concatenate(rew, axis=0),
            'ctx_pool': np.concatenate(pool, axis=0),
        }
        if keep_raw_obs:
            d['raw_obs'] = obs
        return d

    def _relabel_task(self, tid, raw_obs, device, cache_dir, chunk=8192):
        """(N, act_dim) expert labels a*(s) for one task, disk-cached."""
        from hullsnap.experts import ACTOR_STEPS, expert_actions, load_actor
        step = ACTOR_STEPS[self.family]
        cache_path = None
        if cache_dir:
            os.makedirs(cache_dir, exist_ok=True)
            cache_path = os.path.join(
                cache_dir, f'task{tid}_actorstep{step}.npy')
            if os.path.exists(cache_path):
                labels = np.load(cache_path)
                if labels.shape == (raw_obs.shape[0], self.act_dim):
                    return labels, True
                print(f'relabel cache shape mismatch for task {tid} '
                      f'({labels.shape} vs {(raw_obs.shape[0], self.act_dim)}), '
                      'recomputing')
        actor = load_actor(self.family, tid, self.obs_dim, self.act_dim,
                           device=device)
        labels = expert_actions({tid: actor}, raw_obs, device=device,
                                chunk=chunk)[0]
        del actor
        if cache_path:
            np.save(cache_path, labels)
        return labels, False

    def load_train_tasks(self, device='cpu', relabel_cache=True):
        """Flatten + expert-relabel every train task. Returns (and stores)
        the relabel cost record for log.jsonl."""
        cache_dir = os.path.join(self.dir, 'expert_relabel') \
            if relabel_cache else None
        per_task_s, cached_flags = {}, {}
        t_total = time.time()
        for tid in self.splits['train']:
            if tid in self.tasks:
                continue
            d = self._flatten_task(tid, keep_raw_obs=True)
            t0 = time.time()
            d['labels'], was_cached = self._relabel_task(
                tid, d['raw_obs'], device, cache_dir)
            per_task_s[tid] = time.time() - t0
            cached_flags[tid] = was_cached
            del d['raw_obs']  # labels computed; tokens use norm_obs only
            self.tasks[tid] = d
        n_states = sum(d['n'] for d in self.tasks.values())
        self.relabel_stats = {
            'type': 'relabel',
            'family': self.family,
            'n_tasks': len(self.tasks),
            'n_states': int(n_states),
            'total_load_s': time.time() - t_total,
            'relabel_s_total': float(sum(per_task_s.values())),
            'relabel_s_per_task_mean': float(np.mean(list(per_task_s.values()))),
            'n_cached': int(sum(cached_flags.values())),
            'cache_dir': cache_dir,
        }
        print(f'{self.family}: loaded {len(self.tasks)} train tasks, '
              f'{n_states} transitions; relabel '
              f'{self.relabel_stats["relabel_s_total"]:.1f}s '
              f'({self.relabel_stats["n_cached"]} cached)')
        return self.relabel_stats

    # ------------------------------------------------------------------
    # batching
    # ------------------------------------------------------------------

    def sample_batch(self, batch_size, device):
        """Uniform-task DPT batch: per row, a query state + its expert label
        + H context transitions, all from the SAME task's offline data
        (all snapshots mixed). Uses the global np.random stream (caller
        seeds). Returns dict of torch tensors on `device`."""
        S, A, H = self.obs_dim, self.act_dim, self.H
        tids = np.random.choice(np.asarray(self.splits['train']),
                                size=batch_size)
        qs = np.empty((batch_size, S), dtype=np.float32)
        labels = np.empty((batch_size, A), dtype=np.float32)
        cs = np.empty((batch_size, H, S), dtype=np.float32)
        ca = np.empty((batch_size, H, A), dtype=np.float32)
        cns = np.empty((batch_size, H, S), dtype=np.float32)
        cr = np.empty((batch_size, H, 1), dtype=np.float32)
        for tid in np.unique(tids):
            rows = np.where(tids == tid)[0]
            d = self.tasks[int(tid)]
            qi = np.random.randint(0, d['n'], size=len(rows))
            ci = d['ctx_pool'][np.random.randint(
                0, len(d['ctx_pool']), size=(len(rows), H))]
            qs[rows] = d['norm_obs'][qi]
            labels[rows] = d['labels'][qi]
            cs[rows] = d['norm_obs'][ci]
            ca[rows] = d['act'][ci]
            cns[rows] = d['norm_obs'][ci + 1]
            cr[rows] = d['rew'][ci][..., None]
        if self.reward_scale != 1.0:
            cr /= np.float32(self.reward_scale)
        to = lambda x: torch.from_numpy(x).to(device)  # noqa: E731
        return {
            'query_states': to(qs), 'optimal_actions': to(labels),
            'context_states': to(cs), 'context_actions': to(ca),
            'context_next_states': to(cns), 'context_rewards': to(cr),
            'task_ids': tids,
        }

    def build_eval_context(self, tid):
        """Fixed offline few-shot context for one eval task: H transitions
        drawn once with RandomState(EVAL_CONTEXT_BASE_SEED + tid) from the
        task's offline data (train tasks reuse the already-flattened arrays;
        held-out tasks are flattened on demand and dropped)."""
        if tid in self.eval_contexts:
            return self.eval_contexts[tid]
        d = self.tasks.get(tid)
        if d is None:
            d = self._flatten_task(tid, keep_raw_obs=False)
        rng = np.random.RandomState(EVAL_CONTEXT_BASE_SEED + tid)
        ci = d['ctx_pool'][rng.randint(0, len(d['ctx_pool']), size=self.H)]
        ctx_rew = d['rew'][ci][None, :, None].astype(np.float32)
        if self.reward_scale != 1.0:
            ctx_rew = ctx_rew / np.float32(self.reward_scale)
        ctx = {
            'context_states': torch.from_numpy(d['norm_obs'][ci][None]),
            'context_actions': torch.from_numpy(d['act'][ci][None]),
            'context_next_states': torch.from_numpy(d['norm_obs'][ci + 1][None]),
            'context_rewards': torch.from_numpy(ctx_rew),
        }
        self.eval_contexts[tid] = ctx
        return ctx


def eval_context_to(ctx, device):
    return {k: v.to(device) for k, v in ctx.items()}


# ---------------------------------------------------------------------------
# rollout
# ---------------------------------------------------------------------------

def evaluate_episode_dpt(env, state_dim, act_dim, model, max_ep_len,
                         state_mean, state_std, device, context=None,
                         self_context=False, collect=False,
                         collect_hidden=False, reward_scale=1.0,
                         collect_success=False):
    """One greedy DPT episode.

    context: dict of (1, H, .) torch tensors (offline few-shot mode; kept
      FIXED for the whole episode), or None.
    self_context=True: zero-shot-ish mode - the context starts EMPTY and is
      filled with the agent's own (s, a, r, s') transitions from this episode
      (normalized states, emitted actions, rewards divided by `reward_scale`
      exactly as the offline contexts are), keeping a sliding
      window of the most recent model.context_horizon transitions. Resets
      every episode; mutually exclusive with `context`.

    collect / collect_hidden follow hullsnap/rollout.py: collect=True returns
    a 3rd element traj {'states' (raw un-normalized), 'actions', 'rewards'};
    collect_hidden=True adds traj['hidden'] (T, n_layer+1, hidden_size) = the
    residual stream at the LAST token (current query position) per layer.
    collect_success=True (MW; mirrors hullsnap/rollout.py) adds
    traj['successes'] (T,) = info['success'] of env.step's 4th element per
    timestep (0.0 when the env returns no info dict / no 'success' key)."""
    assert not (self_context and context is not None)
    model.eval()
    mean_t = torch.from_numpy(state_mean).to(device=device)
    std_t = torch.from_numpy(state_std).to(device=device)

    if context is not None:
        ctx = eval_context_to(context, device)
    elif self_context:
        H = model.context_horizon
        ctx = {
            'context_states': torch.zeros((1, 0, state_dim), device=device),
            'context_actions': torch.zeros((1, 0, act_dim), device=device),
            'context_next_states': torch.zeros((1, 0, state_dim), device=device),
            'context_rewards': torch.zeros((1, 0, 1), device=device),
        }
    else:
        ctx = {'context_states': None, 'context_actions': None,
               'context_next_states': None, 'context_rewards': None}

    state = env.reset()
    if isinstance(state, tuple):
        state = state[0]

    episode_return, episode_length = 0., 0
    raw_states, raw_actions, raw_rewards = [], [], []
    hidden_rows = [] if (collect and collect_hidden) else None
    success_rows = [] if (collect and collect_success) else None
    for t in range(max_ep_len):
        raw_state = np.asarray(state, dtype=np.float32)
        state_t = torch.from_numpy(raw_state).to(device)
        norm_state = (state_t - mean_t) / std_t
        with torch.no_grad():
            if hidden_rows is not None:
                action_t, hs = model.get_action(
                    norm_state, return_hidden_states=True, **ctx)
                hidden_rows.append(
                    torch.stack(hs, dim=0).detach().cpu().numpy())
            else:
                action_t = model.get_action(norm_state, **ctx)
        action = action_t.detach().cpu().numpy()

        step_result = env.step(action)
        next_state, reward, done = step_result[0], step_result[1], step_result[2]
        if isinstance(next_state, tuple):
            next_state = next_state[0]
        if success_rows is not None:
            info = step_result[3] if len(step_result) > 3 else {}
            success_rows.append(float(info.get('success', 0.0))
                                if isinstance(info, dict) else 0.0)

        if self_context:
            next_norm = (torch.from_numpy(
                np.asarray(next_state, dtype=np.float32)).to(device)
                - mean_t) / std_t
            ctx['context_states'] = torch.cat(
                [ctx['context_states'], norm_state[None, None]], dim=1)[:, -H:]
            ctx['context_actions'] = torch.cat(
                [ctx['context_actions'], action_t[None, None]], dim=1)[:, -H:]
            ctx['context_next_states'] = torch.cat(
                [ctx['context_next_states'], next_norm[None, None]],
                dim=1)[:, -H:]
            ctx['context_rewards'] = torch.cat(
                [ctx['context_rewards'],
                 torch.tensor([[[float(reward) / reward_scale]]],
                              device=device, dtype=torch.float32)],
                dim=1)[:, -H:]

        if collect:
            raw_states.append(raw_state)
            raw_actions.append(action.astype(np.float32))
            raw_rewards.append(float(reward))

        state = next_state
        episode_return += reward
        episode_length += 1
        if done:
            break

    if collect:
        traj = {
            'states': np.stack(raw_states, axis=0).astype(np.float32),
            'actions': np.stack(raw_actions, axis=0).astype(np.float32),
            'rewards': np.asarray(raw_rewards, dtype=np.float32),
        }
        if hidden_rows is not None:
            traj['hidden'] = np.stack(
                hidden_rows[:episode_length], axis=0).astype(np.float32)
        if success_rows is not None:
            # (episode_length,) per-timestep info['success']; the MW episode
            # success convention is max over timesteps (any-time success)
            traj['successes'] = np.asarray(
                success_rows[:episode_length], dtype=np.float32)
        return episode_return, episode_length, traj

    return episode_return, episode_length


# ---------------------------------------------------------------------------
# model construction / checkpoint loading (mirrors dt_common.build_unified_dt
# and load_dt_checkpoint; ckpt format {'model', 'iter', 'args'})
# ---------------------------------------------------------------------------

def build_mini_dpt(a, obs_dim, act_dim):
    """MiniDPT from a train_dpt.py args dict (vars(args) or ckpt['args'])."""
    from hullsnap.models.mini_dpt import MiniDPT
    return MiniDPT(
        state_dim=obs_dim,
        act_dim=act_dim,
        hidden_size=a['embed_dim'],
        context_horizon=a['context_horizon'],
        action_tanh=a.get('action_tanh', False),
        n_layer=a['n_layer'],
        n_head=a['n_head'],
        n_inner=4 * a['embed_dim'],
        activation_function=a['activation_function'],
        n_positions=1024,
        n_ctx=1024,
        resid_pdrop=a['dropout'],
        attn_pdrop=a['dropout'],
        embd_pdrop=a['dropout'],
    )


def load_dpt_checkpoint(ckpt_path, obs_dim, act_dim, device='cpu'):
    ckpt = torch.load(ckpt_path, map_location='cpu')
    ckpt_args = ckpt['args']
    model = build_mini_dpt(ckpt_args, obs_dim, act_dim)
    model.load_state_dict(ckpt['model'], strict=True)
    model = model.to(torch.device(device))
    model.eval()
    return model, ckpt_args, ckpt.get('iter')

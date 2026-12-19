# Shared data-loading / batching / model-construction utilities for the
# HULLSNAP DT scripts (train_pdt.py, probe_theta.py, invert_actions.py).
#
# Refactored out of scripts/train_pdt.py (Task P):
# _pick / discount_cumsum / load_manifest_splits / load_meta / FamilyData /
# subsample_tasks moved here verbatim; additions on top of the D0-validated
# code are marked "Task P addition":
#   FamilyData.load_tasks()           - generalizes load_train_tasks to any split
#   FamilyData.sample_task_segments() - fixed-task offline segment batches
#   build_unified_dt()                - UnifiedDT from a train_pdt args dict
#   load_dt_checkpoint()              - {'model','iter','args'} ckpt -> model
import json
import os
import pickle
import random

import numpy as np
import torch

# D5, prompt composition: base seed of the DETERMINISTIC eval
# prompt in prompt_mode='iid'. Deliberately equal to
# hullsnap/dpt_common.py EVAL_CONTEXT_BASE_SEED (not imported: dpt_common
# imports this module) AND drawn over the same per-task index pool with the
# same RandomState call, so the iid Prompt-DT prompt of task i is a prefix of
# the EXACT transition list the mini-DPT arm receives as its few-shot context.
IID_PROMPT_BASE_SEED = 977000


def _pick(d, keys, required=True, default=None):
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    if required:
        raise KeyError(f'none of {keys} found in {sorted(d.keys())}')
    return default


def discount_cumsum(x, gamma):
    out = np.zeros_like(x)
    out[-1] = x[-1]
    for t in reversed(range(x.shape[0] - 1)):
        out[t] = x[t] + gamma * out[t + 1]
    return out


# E5 (Ant-Goal "extreme" band correction): opt-in task
# exclusion applied inside the split loader. AntGoalEnvCustom.sample_tasks()
# calls np.linspace(pi/2, 3pi/2) without num, so goal ids 30-39 are the first
# ten of fifty points (90 to 123 deg) and id 30 duplicates id 29 at (0, 1.6).
# Re-aggregations drop id 30 via --exclude_task_ids 30; NOTHING changes unless
# a caller opts in (explicit kwarg, set_default_exclude_task_ids(), or the
# HULLSNAP_EXCLUDE_TASK_IDS environment variable). Every existing caller keeps
# its signature; the module-level default exists precisely so that shared code
# such as aggregate_probes.Geom (imported by other scripts) stays untouched.
EXCLUDE_TASK_IDS_ENV = 'HULLSNAP_EXCLUDE_TASK_IDS'
_DEFAULT_EXCLUDE_TASK_IDS = None


def parse_task_ids(spec):
    """Exclusion spec -> {family_or_None: set(ids)}.

    spec is None, an int, a string, or a list of those. Each item is either a
    bare id ('30', 30) that applies to EVERY family, or 'family:ids' with ids
    comma-separated ('ant-goal-custom:30', 'ant-goal-custom:30,31') that
    applies to that family only (matched exactly or through
    data_common.base_family). A string may carry several items separated by
    whitespace or ';'. Multi-family aggregators should always use the
    family-scoped form: task 30 is a legitimate OOD task in every other family.
    """
    out = {}
    if spec is None:
        return out
    if isinstance(spec, (str, int)):
        spec = [spec]
    items = []
    for it in spec:
        if isinstance(it, int):
            items.append(str(it))
        else:
            items.extend(str(it).replace(';', ' ').split())
    for it in items:
        if ':' in it:
            fam, ids = it.split(':', 1)
            fam = fam.strip() or None
        else:
            fam, ids = None, it
        ids = {int(i) for i in ids.replace(',', ' ').split()}
        if ids:
            out.setdefault(fam, set()).update(ids)
    return out


def _ids_for(spec, family):
    ids = set(spec.get(None, ()))
    if family is not None:
        ids |= set(spec.get(family, ()))
        try:
            from .data_common import base_family
            ids |= set(spec.get(base_family(family), ()))
        except ImportError:        # dt_common imported outside the package
            pass
    return sorted(ids)


def set_default_exclude_task_ids(ids):
    """Process-wide opt-in: later load_manifest_splits() calls without an
    explicit exclude_task_ids drop these ids (spec syntax of parse_task_ids)
    from every split of the matching family. None / [] restores the default
    (no exclusion)."""
    global _DEFAULT_EXCLUDE_TASK_IDS
    spec = parse_task_ids(ids)
    _DEFAULT_EXCLUDE_TASK_IDS = spec or None


def resolve_exclude_task_ids(explicit=None, family=None):
    """Sorted task ids to drop for `family` (None: family-agnostic entries
    only). Precedence: explicit argument (an empty list forces no exclusion)
    > set_default_exclude_task_ids() > $HULLSNAP_EXCLUDE_TASK_IDS > [] (the
    current behavior)."""
    if explicit is not None:
        return _ids_for(parse_task_ids(explicit), family)
    if _DEFAULT_EXCLUDE_TASK_IDS:
        return _ids_for(_DEFAULT_EXCLUDE_TASK_IDS, family)
    return _ids_for(parse_task_ids(os.environ.get(EXCLUDE_TASK_IDS_ENV)), family)


def load_manifest_splits(manifest, exclude_task_ids=None):
    src = manifest
    for k in ('task_modes', 'splits'):
        if k in manifest and isinstance(manifest[k], dict):
            src = manifest[k]
            break
    out = {m: [int(i) for i in src[m]] for m in ('train', 'moderate', 'extreme')}
    # E4: variant manifests may define EXTRA splits (the
    # -n10 subsets add 'heldin' = the dropped in-hull train tasks, a held-out
    # interpolation test). They are appended AFTER the canonical three so
    # eval_rollout.py --splits can address them; the trainers keep iterating
    # ('train', 'moderate', 'extreme') explicitly. A manifest with exactly the
    # three canonical keys (every existing family) is returned unchanged.
    if src is not manifest:
        for m, ids in src.items():
            if m not in out and isinstance(ids, (list, tuple)):
                out[m] = [int(i) for i in ids]
    # E5 opt-in exclusion (see resolve_exclude_task_ids): a no-op
    # unless a caller or the environment asks for it.
    ex = set(resolve_exclude_task_ids(exclude_task_ids,
                                      family=manifest.get('family')))
    if ex:
        out = {m: [i for i in ids if i not in ex] for m, ids in out.items()}
    return out


def load_meta(meta):
    out = {}
    out['obs_dim'] = int(_pick(meta, ['obs_dim', 'state_dim']))
    out['act_dim'] = int(_pick(meta, ['act_dim', 'action_dim']))
    out['max_ep_len'] = int(_pick(meta, ['ep_len', 'max_ep_len', 'max_episode_steps'],
                                  required=False, default=200))
    out['state_mean'] = np.asarray(_pick(meta, ['state_mean', 'obs_mean']), dtype=np.float32)
    out['state_std'] = np.asarray(_pick(meta, ['state_std', 'obs_std']), dtype=np.float32)
    out['rtg_target'] = _pick(meta, ['rtg_target_per_task', 'rtg_target', 'target_return'],
                              required=False)
    out['rtg_scale'] = _pick(meta, ['rtg_scale', 'return_scale', 'scale'], required=False)
    expert = _pick(meta, ['expert_return', 'expert_returns'], required=False)
    if expert is None and isinstance(meta.get('per_task'), dict):
        expert = {k: v['expert_return'] for k, v in meta['per_task'].items()}
    out['expert_return'] = expert
    return out


class FamilyData:
    """Per-family loader + sampler for the converted format.

    Training batches follow prompt_dt.prompt_utils.get_batch /get_prompt
    (K-window, left padding, action pad -10, rtg/scale, per-row prompt), but
    sample tasks uniformly and use the stored precomputed rtg.

    prompt_mode (D5 prompt-composition control):
      'traj' - DEFAULT, unchanged D0/D3/D4 behavior: the prompt is a contiguous
               prompt_length-step tail segment of one deterministic-expert
               trajectory from prompt_task{i}.pkl.
      'iid'  - the prompt is prompt_length transitions sampled i.i.d. from the
               task's WHOLE offline dataset (task{i}.pkl, all SAC snapshots
               mixed), i.e. the mini-DPT context distribution expressed in the
               Prompt-DT prompt format. Only the prompt changes; the main
               (R, s, a) K-window stream, the model and the loss are identical.
               Nothing on the 'traj' path reads any of the iid state."""

    def __init__(self, data_dir, family, meta, splits, K, prompt_length,
                 rtg_scale, max_trajs_per_task=0, prompt_mode='traj'):
        self.dir = os.path.join(data_dir, family)
        self.family = family
        self.meta = meta
        self.splits = splits
        self.K = K
        self.prompt_length = prompt_length
        self.rtg_scale = rtg_scale
        self.max_trajs_per_task = max_trajs_per_task
        self.state_mean = meta['state_mean']
        self.state_std = meta['state_std']
        self.obs_dim = meta['obs_dim']
        self.act_dim = meta['act_dim']
        self.max_ep_len = meta['max_ep_len']
        self.trajs = {}
        self.traj_lens = {}
        self.p_sample = {}
        self.prompt_bank = {}
        self.prompt_best = {}
        # D5 prompt-composition state (only touched when prompt_mode == 'iid')
        if prompt_mode not in ('traj', 'iid'):
            raise ValueError(f"unknown prompt_mode {prompt_mode!r} "
                             "(expected 'traj' or 'iid')")
        self.prompt_mode = prompt_mode
        self._flat = {}            # tid -> flat per-transition arrays
        self._iid_eval_prompt = {}  # tid -> fixed eval prompt row (7-tuple)

    def _check_traj(self, traj, task_id):
        assert traj['observations'].shape[1] == self.obs_dim, \
            f'task{task_id}: obs dim {traj["observations"].shape[1]} != meta {self.obs_dim}'
        assert traj['actions'].shape[1] == self.act_dim, \
            f'task{task_id}: act dim {traj["actions"].shape[1]} != meta {self.act_dim}'
        if 'rtg' not in traj:
            traj['rtg'] = np.append(
                discount_cumsum(traj['rewards'].astype(np.float32), 1.), 0.).astype(np.float32)
        traj['norm_observations'] = (
            (traj['observations'] - self.state_mean) / self.state_std).astype(np.float32)
        return traj

    def load_tasks(self, task_ids):
        # Task P addition: same loading path as load_train_tasks, any task set
        # (probe needs moderate/extreme task{i}.pkl too). Idempotent per task.
        for tid in task_ids:
            if tid in self.trajs:
                continue
            with open(os.path.join(self.dir, f'task{tid}.pkl'), 'rb') as f:
                trajs = pickle.load(f)
            if self.max_trajs_per_task > 0:
                trajs = trajs[:self.max_trajs_per_task]
            trajs = [self._check_traj(t, tid) for t in trajs]
            lens = np.array([len(t['observations']) for t in trajs])
            self.trajs[tid] = trajs
            self.traj_lens[tid] = lens
            self.p_sample[tid] = lens / lens.sum()

    def load_train_tasks(self):
        self.load_tasks(self.splits['train'])
        n_traj = sum(len(v) for v in self.trajs.values())
        n_steps = sum(v.sum() for v in self.traj_lens.values())
        print(f'{self.family}: loaded {len(self.trajs)} train tasks, '
              f'{n_traj} trajectories, {n_steps} timesteps')

    def load_prompt_bank(self, task_ids):
        for tid in task_ids:
            if tid in self.prompt_bank:
                continue
            with open(os.path.join(self.dir, f'prompt_task{tid}.pkl'), 'rb') as f:
                bank = pickle.load(f)
            bank = [self._check_traj(t, tid) for t in bank]
            self.prompt_bank[tid] = bank
            self.prompt_best[tid] = int(np.argmax([t['rewards'].sum() for t in bank]))

    def _segment(self, traj, si, max_len):
        s = traj['norm_observations'][si:si + max_len]
        a = traj['actions'][si:si + max_len]
        r = traj['rewards'][si:si + max_len].reshape(-1, 1)
        d = traj['terminals'][si:si + max_len].astype(np.int64)
        rtg = traj['rtg'][si:si + max_len + 1].reshape(-1, 1)
        ts = traj['timesteps'][si:si + max_len].astype(np.int64) if 'timesteps' in traj \
            else np.arange(si, si + len(s))
        ts = np.minimum(ts, self.max_ep_len - 1)
        tlen = s.shape[0]
        if rtg.shape[0] <= tlen:
            rtg = np.concatenate([rtg, np.zeros((1, 1), dtype=rtg.dtype)], axis=0)
        pad = max_len - tlen
        s = np.concatenate([np.zeros((pad, self.obs_dim), dtype=np.float32), s], axis=0)
        a = np.concatenate([np.ones((pad, self.act_dim), dtype=np.float32) * -10., a], axis=0)
        r = np.concatenate([np.zeros((pad, 1), dtype=np.float32), r], axis=0)
        d = np.concatenate([np.ones(pad, dtype=np.int64) * 2, d], axis=0)
        rtg = np.concatenate([np.zeros((pad, 1), dtype=np.float32), rtg], axis=0) / self.rtg_scale
        ts = np.concatenate([np.zeros(pad, dtype=np.int64), ts], axis=0)
        mask = np.concatenate([np.zeros(pad), np.ones(tlen)], axis=0)
        return s, a, r, d, rtg, ts, mask

    def _prompt_segment(self, tid, stochastic):
        # D5: dispatcher only. prompt_mode='traj' (default) runs the verbatim
        # D0 body below; 'iid' runs the transition-set prompt.
        if self.prompt_mode == 'iid':
            return self._prompt_segment_iid(tid)
        return self._prompt_segment_traj(tid, stochastic)

    def _prompt_segment_traj(self, tid, stochastic):
        bank = self.prompt_bank[tid]
        if stochastic:
            traj = bank[random.randint(0, len(bank) - 1)]
        else:
            traj = bank[self.prompt_best[tid]]
        si = max(0, traj['rewards'].shape[0] - self.prompt_length - 1)
        s, a, r, d, rtg, ts, mask = self._segment(traj, si, self.prompt_length)
        return s, a, r, d, rtg[:-1], ts, mask

    # ------------------------------------------------------------------
    # D5: iid-transition prompts. Everything below is dead code
    # when prompt_mode == 'traj'.
    # ------------------------------------------------------------------

    def flat_task(self, tid):
        """Flat per-transition view of ONE task's whole offline dataset.

        Concatenation order and the valid-index `pool` are bit-identical to
        hullsnap/dpt_common.py DPTFamilyData._flatten_task: trajectories in
        pickle order, trajectory-final steps excluded from the pool (mini-DPT
        needs s' = obs[t+1]; we keep the same exclusion so the two arms draw
        from the SAME index set). Cached per task."""
        if tid in self._flat:
            return self._flat[tid]
        self.load_tasks([tid])
        trajs = self.trajs[tid]
        pool, base = [], 0
        ts_parts = []
        for t in trajs:
            n = t['observations'].shape[0]
            pool.append(np.arange(base, base + n - 1, dtype=np.int64))
            base += n
            ts = (t['timesteps'].astype(np.int64) if 'timesteps' in t
                  else np.arange(n, dtype=np.int64))
            ts_parts.append(np.minimum(ts, self.max_ep_len - 1))
        d = {
            'norm_obs': np.concatenate(
                [t['norm_observations'] for t in trajs], axis=0),
            'act': np.concatenate(
                [t['actions'] for t in trajs], axis=0).astype(np.float32),
            'rew': np.concatenate(
                [t['rewards'] for t in trajs], axis=0).astype(np.float32),
            'term': np.concatenate(
                [t['terminals'] for t in trajs], axis=0).astype(np.int64),
            # traj['rtg'] is length n+1 (trailing 0 appended by _check_traj);
            # the per-transition rtg is the first n entries
            'rtg': np.concatenate(
                [t['rtg'][:t['observations'].shape[0]] for t in trajs],
                axis=0).astype(np.float32),
            'ts': np.concatenate(ts_parts, axis=0),
            'pool': np.concatenate(pool, axis=0),
        }
        self._flat[tid] = d
        return d

    def _iid_prompt_row(self, tid, idx):
        """One prompt row (the 7-tuple _stack consumes) from flat indices.

        Same per-token content as a 'traj' prompt step (normalized state,
        action, raw reward, terminal, rtg/rtg_scale, in-episode timestep,
        mask=1) - only the JOINT distribution over the prompt_length steps
        changes (iid over the whole behavior dataset vs one contiguous expert
        tail). No padding: every drawn transition is valid, so mask is all 1."""
        d = self._flat[tid]
        s = d['norm_obs'][idx]
        a = d['act'][idx]
        r = d['rew'][idx].reshape(-1, 1)
        term = d['term'][idx]
        rtg = d['rtg'][idx].reshape(-1, 1) / self.rtg_scale
        ts = d['ts'][idx]
        mask = np.ones(len(idx), dtype=np.float64)
        return s, a, r, term, rtg, ts, mask

    def _prompt_segment_iid(self, tid):
        """Training prompt: prompt_length iid transitions of `tid`, drawn from
        the GLOBAL np.random stream (caller seeds), matching the mini-DPT
        trainer's context sampling (dpt_common.DPTFamilyData.sample_batch)."""
        d = self.flat_task(tid)
        idx = d['pool'][np.random.randint(0, len(d['pool']),
                                          size=self.prompt_length)]
        return self._iid_prompt_row(tid, idx)

    def iid_eval_prompt_row(self, tid):
        """Deterministic eval prompt: prompt_length transitions drawn ONCE with
        RandomState(IID_PROMPT_BASE_SEED + tid) - the same generator, the same
        pool and the same call as dpt_common.DPTFamilyData.build_eval_context,
        so this is a prefix of the mini-DPT few-shot context for that task.
        Fixed across seeds and iterations (the 'traj' eval prompt is likewise
        deterministic: the best-return bank trajectory).

        Held-out tasks are flattened on demand and their bulk arrays dropped
        again once the (tiny) prompt has been materialized."""
        if tid in self._iid_eval_prompt:
            return self._iid_eval_prompt[tid]
        was_loaded = tid in self.trajs
        d = self.flat_task(tid)
        rng = np.random.RandomState(IID_PROMPT_BASE_SEED + tid)
        idx = d['pool'][rng.randint(0, len(d['pool']),
                                    size=self.prompt_length)]
        row = tuple(np.ascontiguousarray(x)
                    for x in self._iid_prompt_row(tid, idx))
        self._iid_eval_prompt[tid] = row
        if not was_loaded:
            for cache in (self.trajs, self.traj_lens, self.p_sample, self._flat):
                cache.pop(tid, None)
        return row

    def sample_batch(self, batch_size, device, stochastic_prompt=True):
        task_ids = [random.choice(self.splits['train']) for _ in range(batch_size)]
        rows = []
        prows = []
        for tid in task_ids:
            j = int(np.random.choice(len(self.trajs[tid]), p=self.p_sample[tid]))
            traj = self.trajs[tid][j]
            si = random.randint(0, traj['rewards'].shape[0] - 1)
            rows.append(self._segment(traj, si, self.K))
            prows.append(self._prompt_segment(tid, stochastic_prompt))
        batch = self._stack(rows, device)
        prompt = self._stack(prows, device)
        return prompt, batch

    def sample_task_segments(self, tid, n, device, stochastic_prompt=True):
        # Task P addition: n offline segments of ONE task, batched exactly like
        # training rows (same _segment / _prompt_segment / _stack path, same
        # global random/np.random streams -- caller seeds them).
        rows = []
        prows = []
        for _ in range(n):
            j = int(np.random.choice(len(self.trajs[tid]), p=self.p_sample[tid]))
            traj = self.trajs[tid][j]
            si = random.randint(0, traj['rewards'].shape[0] - 1)
            rows.append(self._segment(traj, si, self.K))
            prows.append(self._prompt_segment(tid, stochastic_prompt))
        return self._stack(prows, device), self._stack(rows, device)

    def eval_prompt(self, tid, device):
        row = (self.iid_eval_prompt_row(tid) if self.prompt_mode == 'iid'
               else self._prompt_segment(tid, stochastic=False))
        return self._stack([row], device)

    @staticmethod
    def _stack(rows, device):
        cols = list(zip(*rows))
        dtypes = [torch.float32, torch.float32, torch.float32, torch.long,
                  torch.float32, torch.long, torch.float32]
        return tuple(
            torch.from_numpy(np.stack(c, axis=0)).to(dtype=dt, device=device)
            for c, dt in zip(cols, dtypes))

    def rtg_target_for(self, tid, cli_target=None, target_mult=1.0):
        # rtg sweep: target_mult scales ambition sign-safely:
        # target = base + (mult - 1) * |base|, so mult=1.1 moves a negative
        # expert return 10% toward 0 (more ambitious) instead of 10% more
        # negative. mult=1.0 (default) is a no-op; behavior unchanged.
        base = self._rtg_target_base(tid, cli_target)
        m = float(target_mult)
        if m != 1.0:
            base = base + (m - 1.0) * abs(base)
        return base

    def _rtg_target_base(self, tid, cli_target=None):
        if cli_target is not None:
            return float(cli_target)
        t = self.meta['rtg_target']
        if isinstance(t, dict):
            return float(t.get(str(tid), t.get(tid)))
        if isinstance(t, (list, tuple)):
            return float(t[tid])
        if t is not None:
            return float(t)
        er = self.meta['expert_return']
        if isinstance(er, dict):
            return float(er.get(str(tid), er.get(tid)))
        if isinstance(er, (list, tuple)):
            return float(er[tid])
        raise ValueError('no rtg target in meta.json; pass --rtg_target')


def subsample_tasks(task_ids, n):
    if n <= 0 or n >= len(task_ids):
        return list(task_ids)
    inds = np.unique(np.linspace(0, len(task_ids) - 1, n).round().astype(int))
    return [task_ids[i] for i in inds]


def load_family(data_dir, family, K, prompt_length, rtg_scale=None,
                max_trajs_per_task=0, prompt_mode='traj'):
    """manifest.json + meta.json + FamilyData for one converted family.
    Returns (data, manifest). rtg_scale=None resolves from meta.json."""
    fam_dir = os.path.join(data_dir, family)
    with open(os.path.join(fam_dir, 'manifest.json')) as f:
        manifest = json.load(f)
    with open(os.path.join(fam_dir, 'meta.json')) as f:
        meta = load_meta(json.load(f))
    splits = load_manifest_splits(manifest)
    if rtg_scale is not None:
        rtg_scale = float(rtg_scale)
    elif meta['rtg_scale'] is not None:
        rtg_scale = float(meta['rtg_scale'])
    else:
        raise ValueError('no rtg scale in meta.json; pass rtg_scale')
    data = FamilyData(data_dir, family, meta, splits, K=K,
                      prompt_length=prompt_length, rtg_scale=rtg_scale,
                      max_trajs_per_task=max_trajs_per_task,
                      prompt_mode=prompt_mode)
    return data, manifest


def build_unified_dt(a, obs_dim, act_dim, max_ep_len,
                     state_mean=None, state_std=None):
    """UnifiedDT from a train_pdt.py args dict (vars(args) or ckpt['args']).
    Single source of truth for the arch-hyperparameter -> constructor mapping.

    fix arm: mode/context-encoder keys are read with .get so old
    checkpoints (no 'mode' key) still build the D0 prompt_attention model with
    an unchanged construction path. state_mean/std are only needed to BUILD a
    fresh 'stats' encoder with real de-normalization constants; a checkpoint
    reload without them is fine (the constants live in registered buffers and
    load_state_dict restores them)."""
    from hullsnap.models.unified_dt import UnifiedDT
    mode = a.get('mode', 'prompt_attention')
    fix_kwargs = {}
    if mode == 'context_z':
        fix_kwargs = dict(
            z_dim=a.get('z_dim', 8),
            context_encoder=a.get('context_encoder', 'gru'),
            context_hidden=a.get('context_hidden', 64),
            stats_family=a.get('family'),
            state_mean=state_mean,
            state_std=state_std,
        )
    return UnifiedDT(
        state_dim=obs_dim,
        act_dim=act_dim,
        mode=mode,
        max_length=a['K'],
        max_ep_len=max_ep_len,
        hidden_size=a['embed_dim'],
        n_layer=a['n_layer'],
        n_head=a['n_head'],
        n_inner=4 * a['embed_dim'],
        activation_function=a['activation_function'],
        n_positions=1024,
        resid_pdrop=a['dropout'],
        attn_pdrop=a['dropout'],
        **fix_kwargs,
    )


def load_dt_checkpoint(ckpt_path, obs_dim, act_dim, max_ep_len, device='cpu'):
    """Load a train_pdt.py checkpoint ({'model','iter','args'}) into a freshly
    built UnifiedDT (strict=True). Returns (model.eval(), ckpt_args, iter)."""
    ckpt = torch.load(ckpt_path, map_location='cpu')
    ckpt_args = ckpt['args']
    model = build_unified_dt(ckpt_args, obs_dim, act_dim, max_ep_len)
    model.load_state_dict(ckpt['model'], strict=True)
    model = model.to(device=torch.device(device))
    model.eval()
    return model, ckpt_args, ckpt.get('iter')


# ---------------------------------------------------------------------------
# Manifest adapters for hullsnap.task_metric (Task P addition).
# task_metric.py is used unchanged; these helpers feed it from
# our converted-dataset manifest.json (theta list + task_modes + hull block).
# ---------------------------------------------------------------------------

def thetas_from_manifest(manifest):
    """(n_tasks, d_theta) float array from manifest['theta']."""
    th = np.asarray(manifest['theta'], dtype=float)
    if th.ndim == 1:
        th = th.reshape(-1, 1)
    return th


def train_thetas_from_manifest(manifest):
    """dict idx -> theta row: the train_thetas argument of
    task_metric.hull_dist / nearest_train."""
    th = thetas_from_manifest(manifest)
    return {int(i): th[int(i)] for i in manifest['task_modes']['train']}


def hull_dist_manifest(env_name, theta_star, manifest, train_thetas=None):
    """Euclidean finite-hull distance against a HULLSNAP manifest's train tasks."""
    from hullsnap.task_metric import hull_dist
    if train_thetas is None:
        train_thetas = train_thetas_from_manifest(manifest)
    return hull_dist(env_name, theta_star, train_thetas)


def hull_interval_from_manifest(manifest):
    """[lo, hi] when manifest['hull'] is the 1-D interval type, else None
    (hull-boundary guide lines in 1-D saturation plots)."""
    hull = manifest.get('hull') or {}
    if hull.get('type') == 'interval':
        lo, hi = hull['bounds']
        return float(lo), float(hi)
    return None

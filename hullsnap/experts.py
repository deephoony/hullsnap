# Per-task SAC expert actors for the action-inversion probe.
#
# Source assets (read only): <offline data root>/<family>/goal_idx{i}/
#   actor_step{S}.pkl  - plain state_dict of rlkit pytorch_sac DiagGaussianActor
#   (rlkit/torch/pytorch_sac/agent/actor.py of the data-collection code):
#   trunk = Linear(obs,1024) -> ReLU -> Linear(1024,1024) -> ReLU -> Linear(1024, 2*act)
#   forward: mu, log_std = trunk(obs).chunk(2); log_std squashed into [-5, 2];
#   deterministic action = tanh(mu) (SquashedNormal.mean), already in the
#   NormalizedBoxEnv [-1,1] action space. Input = RAW env obs (obs_absmax=None
#   at collection => NO obs normalization). Verified against a loaded
#   state_dict: keys trunk.{0,2,4}.{weight,bias}, shapes (1024,obs)/(1024,1024)/
#   (2*act,1024).
import os

import numpy as np
import torch
import torch.nn as nn

from .data_common import base_family

# Where the read-only SAC snapshots live: $HULLSNAP_EXPERT_ROOT first, then
# $HULLSNAP_OFFLINE_DATA, then ./offline_data (resolved at import time).
SRC_ROOT_CANDIDATES = (
    os.environ.get('HULLSNAP_EXPERT_ROOT'),
    os.environ.get('HULLSNAP_OFFLINE_DATA'),
    'offline_data',
)
SRC_ROOT = next((p for p in SRC_ROOT_CANDIDATES if p and os.path.isdir(p)),
                'offline_data')

class _FamilyStepMap(dict):
    """ACTOR_STEPS with a variant-family fallback (E4):
    ACTOR_STEPS['cheetah-vel-n10'] -> ACTOR_STEPS['cheetah-vel-custom'] via
    hullsnap.data_common.base_family. Known keys are served by dict itself, so
    every lookup of an existing family name is unchanged; unknown non-variant
    names still raise KeyError."""

    def __missing__(self, family):
        base = base_family(family)
        if base != family and dict.__contains__(self, base):
            return dict.__getitem__(self, base)
        raise KeyError(family)


# final SAC snapshot per family (counted present for all 40 tasks in the spec)
ACTOR_STEPS = _FamilyStepMap({
    'cheetah-vel-custom': 1000000,
    'ant-goal-custom': 3000000,
    'mw-reach': 500000,
    'mw-push': 2000000,   # verified on disk: goal_idx{0..39}/actor_step2000000.pkl (D4)
    # D4 MuJoCo families: verified on disk,
    # goal_idx{0..39}/actor_step1000000.pkl under the offline data root
    'ant-dir-custom': 1000000,
    'walker-mass': 1000000,
    'hopper-mass': 1000000,
    # D6 families: verified on disk, goal_idx{0..39}/actor_step<N>.pkl
    'humanoid-dir-custom': 1000000,
    'hopper-friction': 1000000,
    'walker-friction': 1000000,
    'mw-reach-wall': 750000,
    'mw-pick-place': 2000000,
    'mw-soccer': 1500000,
    'mw-plate-slide': 1000000,
})

LOG_STD_BOUNDS = (-5., 2.)  # irrelevant for the deterministic action, kept for record


class ExpertActor(nn.Module):
    """Minimal self-contained reconstruction of DiagGaussianActor (hidden 1024,
    depth 2). load_state_dict is strict: key/shape mismatch = wrong arch."""

    def __init__(self, obs_dim, act_dim, hidden_dim=1024):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.trunk = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim), nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 2 * act_dim))

    @torch.no_grad()
    def det_action(self, obs):
        """Deterministic (eval) action: tanh-squashed mean, in [-1,1].
        obs: (..., obs_dim) float tensor of RAW env observations."""
        mu, _log_std = self.trunk(obs).chunk(2, dim=-1)
        return torch.tanh(mu)


def family_root(family, src_root=None):
    """Root that actually holds <root>/<family>/. An explicit src_root is
    honoured verbatim; otherwise the SRC_ROOT_CANDIDATES are tried in order.
    A task-count variant (cheetah-vel-n10, ...) has no bank of its own and
    resolves the BASE family's directory (base_family)."""
    if src_root is not None:
        return src_root
    base = base_family(family)
    for p in SRC_ROOT_CANDIDATES:
        if p and os.path.isdir(os.path.join(p, base)):
            return p
    return SRC_ROOT


def actor_path(family, task_id, src_root=None, step=None):
    step = ACTOR_STEPS[family] if step is None else step
    base = base_family(family)
    return os.path.join(family_root(base, src_root), base,
                        f'goal_idx{task_id}', f'actor_step{step}.pkl')


def load_actor(family, task_id, obs_dim, act_dim, src_root=None,
               step=None, device='cpu'):
    path = actor_path(family, task_id, src_root=src_root, step=step)
    if not os.path.exists(path) and step is None:
        # D4 fallback: a re-run task can carry a different final
        # snapshot step (verified case: mw-push goal_idx11 has 3000000 where
        # the other 39 tasks have 2000000). Use the LATEST available snapshot.
        import glob
        import re
        base = base_family(family)
        cands = glob.glob(os.path.join(family_root(base, src_root), base,
                                       f'goal_idx{task_id}', 'actor_step*.pkl'))
        if cands:
            path = max(cands, key=lambda p: int(
                re.search(r'actor_step(\d+)\.pkl$', p).group(1)))
            print(f'NOTE: {family} task {task_id}: canonical actor step '
                  f'{ACTOR_STEPS[family]} absent, using {os.path.basename(path)}')
    sd = torch.load(path, map_location='cpu')
    actor = ExpertActor(obs_dim, act_dim)
    actor.load_state_dict(sd, strict=True)
    actor.eval()
    return actor.to(torch.device(device))


def load_all_actors(family, obs_dim, act_dim, n_tasks=40, src_root=None,
                    step=None, device='cpu'):
    """dict task_id -> ExpertActor for ALL tasks of the family."""
    return {i: load_actor(family, i, obs_dim, act_dim, src_root=src_root,
                          step=step, device=device)
            for i in range(n_tasks)}


@torch.no_grad()
def expert_actions(actors, states, device='cpu', chunk=8192):
    """Deterministic expert actions of every actor on every state.

    actors: dict task_id -> ExpertActor (iterated in sorted key order)
    states: (N, obs_dim) float32 numpy array of RAW observations
    returns (n_actors, N, act_dim) float32 numpy array, rows in sorted-id order.
    """
    keys = sorted(actors.keys())
    states_t = torch.from_numpy(np.asarray(states, dtype=np.float32)).to(device)
    out = []
    for k in keys:
        acts = []
        for lo in range(0, states_t.shape[0], chunk):
            acts.append(actors[k].det_action(states_t[lo:lo + chunk]).cpu())
        out.append(torch.cat(acts, dim=0))
    return torch.stack(out, dim=0).numpy().astype(np.float32)


@torch.no_grad()
def rollout_actor(actor, env, max_ep_len=200, device=None):
    """One deterministic-actor episode in a NormalizedBoxEnv-wrapped env.
    Returns (episode_return, episode_length). Used by the eval-CSV sanity check.
    device=None (default) uses the actor's own device - required when the
    caller loaded actors on cuda (the D2 validation ran on
    cpu only, and the cpu-obs/cuda-actor mismatch first surfaced on D3)."""
    if device is None:
        device = next(actor.parameters()).device
    state = env.reset()
    if isinstance(state, tuple):
        state = state[0]
    episode_return, episode_length = 0., 0
    for _ in range(max_ep_len):
        obs = torch.from_numpy(np.asarray(state, dtype=np.float32)).to(device)
        action = actor.det_action(obs).cpu().numpy()
        step_result = env.step(action)
        state, reward, done = step_result[0], step_result[1], step_result[2]
        episode_return += reward
        episode_length += 1
        if done:
            break
    return episode_return, episode_length

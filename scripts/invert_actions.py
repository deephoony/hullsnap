# Action-inversion probe (Task I).
#
# Decodes theta_hat(t) from a logged DT rollout (eval_rollout.py npz) by
# comparing each emitted action a_t against the deterministic actions of ALL
# 40 per-task SAC expert actors on the same state:
#   hard: theta_hat(t) = theta[argmin_j ||a_t - a*_j(s_t)||_2]
#   soft: theta_hat(t) = sum_j softmax_j(-||a_t - a*_j(s_t)||^2 / tau) theta_j
# tau is selected on TRAIN-task timesteps (min MSE to the true theta) unless
# --tau is given. Aggregates per task (mean, std, top-1 identification
# hit-rate) with the hull-distance axis from hullsnap.task_metric.
#
# For cheetah-vel-custom the ACHIEVED VELOCITY time series is additionally
# read directly off the logged raw states; the obs index is verified by
# correlating per-task mean obs dims with the target velocity on converted
# deterministic expert data (expected index 8 = qvel[0], see
# hullsnap/envs/half_cheetah_vel.py obs layout: qpos[1:9] ++ qvel[0:9] ++ com).
#
# Expert-actor loading is sanity-checked by rolling the task-0 actor in the
# real env and matching its eval{i}.csv return within noise.
#
# Outputs under <out_root>/<family>/:
#   inversion_<run_name>.csv   per-(mode, task) theta_hat stats + hull_dist + split
#   saturation_<run_name>.png  saturation plot (theta_hat + achieved velocity)
#   inversion_<run_name>.json  tau per mode, sanity + velocity-index details
#   (--t_window LO HI appends _t{LO}-{HI} to all three names)
#
# first-step readout: --t_window LO HI restricts the
# per-step inversion (expert-action distances, tau selection, top-1 hits) AND
# the per-task aggregation (theta_hat stats, achieved velocity / heading; the
# steady columns then average over the window instead of t >= steady_t) to the
# rows with LO <= t <= HI. Per-episode fields (n_episodes, return_mean) stay
# whole-episode. Without the flag the script is bit-identical to before.
#
# Run with MuJoCo 2.1 and mujoco-py set up (the sanity rollout needs MuJoCo):
#   export LD_LIBRARY_PATH=$HOME/.mujoco/mujoco210/bin:/usr/lib/nvidia \
#          MUJOCO_PY_MUJOCO_PATH=$HOME/.mujoco/mujoco210
#   python scripts/invert_actions.py \
#       --family cheetah-vel-custom \
#       --rollouts $HULLSNAP_DATA/analysis/cheetah-vel-custom/rollouts_<run>/
import sys

import argparse
import csv
import glob
import json
import os
import pickle
import time

import numpy as np

HULLSNAP_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if HULLSNAP_ROOT not in sys.path:
    sys.path.insert(0, HULLSNAP_ROOT)

from hullsnap.data_common import base_family, read_eval_csv  # noqa: E402
from hullsnap.dt_common import (  # noqa: E402
    hull_interval_from_manifest, load_manifest_splits, thetas_from_manifest,
    train_thetas_from_manifest)
from hullsnap.experts import (  # noqa: E402
    ACTOR_STEPS, expert_actions, load_all_actors, rollout_actor)
from hullsnap.task_metric import hull_dist  # noqa: E402

# Okabe-Ito colorblind-safe hues; identity is never carried by color alone
# (distinct markers + line styles + direct legend on every panel).
C_SOFT, C_HARD, C_VEL = '#0072B2', '#E69F00', '#009E73'
C_NEUTRAL, C_BAND = '#666666', '#cccccc'


def collect_rollout_files(paths):
    files = []
    for p in paths:
        if os.path.isdir(p):
            files.extend(sorted(glob.glob(os.path.join(p, 'rollout_*.npz'))))
        else:
            files.append(p)
    if not files:
        raise FileNotFoundError(f'no rollout_*.npz under {paths}')
    return files


def mode_of_file(path):
    stem = os.path.splitext(os.path.basename(path))[0]
    return stem[len('rollout_'):] if stem.startswith('rollout_') else stem


def sanity_check_actor(family, actors, task_id, episodes, src_root, seed=0):
    """Roll the task_id expert actor in the real env; compare with the last
    eval{i}.csv rows (the actor snapshot postdates the last CSV row by one
    save interval, so 'within noise' is judged against the tail of the CSV
    learning curve). Returns a result dict; raises on gross mismatch."""
    from hullsnap.envs import make_env
    env = make_env(family, task_id)
    env.seed(seed * 1000 + task_id)
    rets = [rollout_actor(actors[task_id], env)[0] for _ in range(episodes)]
    ours = float(np.mean(rets))

    rows = read_eval_csv(family, task_id, src_root)
    steps = sorted({s for s, _ in rows})
    tail_steps = steps[-3:]
    tail = [er for s, er in rows if s in tail_steps]
    ref_mean = float(np.mean(tail))
    ref_spread = float(np.max(tail) - np.min(tail))
    tol = max(3 * ref_spread, 0.3 * abs(ref_mean), 2.0)
    ok = abs(ours - ref_mean) <= tol
    result = {
        'task_id': task_id, 'episodes': episodes,
        'actor_step': ACTOR_STEPS[family],
        'rollout_returns': [float(r) for r in rets],
        'rollout_mean': ours,
        'csv_tail_steps': tail_steps, 'csv_tail_returns': tail,
        'csv_ref_mean': ref_mean, 'csv_ref_spread': ref_spread,
        'tolerance': tol, 'pass': bool(ok),
    }
    print(f'expert sanity task {task_id}: rollout mean {ours:.3f} vs CSV tail '
          f'mean {ref_mean:.3f} (spread {ref_spread:.3f}, tol {tol:.3f}) '
          f'-> {"PASS" if ok else "FAIL"}')
    if not ok:
        raise RuntimeError(
            f'expert actor sanity check FAILED for {family} task {task_id}: '
            f'env rollout {ours:.3f} vs eval CSV {ref_mean:.3f} (tol {tol:.3f}). '
            'Actor architecture / env construction mismatch?')
    return result


def verify_velocity_index(family, data_dir, thetas, train_ids,
                          n_trajs_per_task=3):
    """Find the raw-obs dim whose per-task mean best correlates with the
    target velocity, using converted DETERMINISTIC expert trajectories of the
    train tasks. Expected: index 8 (qvel[0])."""
    per_task_mean = []
    used_ids = []
    for tid in train_ids:
        with open(os.path.join(data_dir, family, f'task{tid}.pkl'), 'rb') as f:
            trajs = pickle.load(f)
        det = [t for t in trajs if t.get('deterministic', False)]
        if not det:
            det = trajs  # stochastic-only family: still usable, noisier
        det = sorted(det, key=lambda t: -float(t['rewards'].sum()))[:n_trajs_per_task]
        obs = np.concatenate([t['observations'] for t in det], axis=0)
        per_task_mean.append(obs.mean(axis=0))
        used_ids.append(tid)
    per_task_mean = np.stack(per_task_mean)          # (n_train, obs_dim)
    targets = thetas[used_ids, 0]                     # (n_train,)
    corrs = np.zeros(per_task_mean.shape[1])
    for j in range(per_task_mean.shape[1]):
        col = per_task_mean[:, j]
        if np.std(col) < 1e-9:
            continue
        corrs[j] = np.corrcoef(col, targets)[0, 1]
    best = int(np.argmax(np.abs(corrs)))
    order = np.argsort(-np.abs(corrs))[:3]
    print('velocity-index verification (corr of per-task mean obs dim vs '
          'target velocity on expert data):')
    for j in order:
        print(f'  obs[{j}]: corr {corrs[j]:+.4f}')
    if abs(corrs[best]) < 0.95:
        print(f'WARNING: best velocity correlation only {corrs[best]:+.3f}')
    if best != 8:
        print(f'WARNING: best index {best} != expected 8 (qvel[0]); using {best}')
    return best, {int(j): float(corrs[j]) for j in order}


def select_tau(d2, theta_true, thetas, train_mask):
    """Grid-select the softmax temperature on train-task timesteps:
    minimize mean ||theta_soft - theta_true||^2. d2: (N, n_tasks)."""
    sel = train_mask
    if not sel.any():
        print('WARNING: no train-split timesteps in this rollout; '
              'selecting tau on ALL timesteps')
        sel = np.ones(len(d2), dtype=bool)
    med = float(np.median(d2[sel]))
    grid = np.geomspace(0.02, 50, 21) * max(med, 1e-8)
    best_tau, best_mse = None, np.inf
    for tau in grid:
        soft = soft_theta(d2[sel], thetas, tau)
        mse = float(np.mean(np.sum((soft - theta_true[sel]) ** 2, axis=1)))
        if mse < best_mse:
            best_tau, best_mse = float(tau), mse
    if best_tau in (float(grid[0]), float(grid[-1])):
        print(f'WARNING: selected tau {best_tau:.4g} sits at the grid boundary '
              f'[{grid[0]:.4g}, {grid[-1]:.4g}]; a top-boundary tau means '
              'near-uniform soft weights (action distances carry little task '
              'signal, e.g. an early-training policy) \u2014 soft theta_hat then '
              'collapses to the prior mean over all 40 thetas')
    return best_tau, best_mse, med


def soft_theta(d2, thetas, tau):
    """softmax(-d2/tau) @ thetas. d2: (N, n_tasks) -> (N, d_theta)."""
    z = -d2 / tau
    z = z - z.max(axis=1, keepdims=True)
    w = np.exp(z)
    w /= w.sum(axis=1, keepdims=True)
    return w @ thetas


# ---------------------------------------------------------------------------
# D4 MuJoCo family analysis spaces.
#
# Soft inversion is a WEIGHTED AVERAGE of candidate thetas, so it must run in
# a space where averaging is meaningful:
#   walker-mass / hopper-mass: theta = 1.5**linspace(-2,2,40) is a geometric
#     grid; averaging raw mass scales biases theta_hat heavy. Average the
#     log-exponent u = log_1.5(theta) instead (manifest log_bounds space); all
#     D4 slopes are quantified in u.
#   ant-dir-custom: theta = direction in [0, 2pi) is CIRCULAR (manifest hull
#     flags circular/period); averaging raw radians is meaningless across the
#     0/2pi cut. Average unit vectors (cos, sin) and decode with atan2;
#     per-task stats use circular means, the resultant length R diagnoses
#     estimate concentration (R ~ 0 = weights spread around the circle, e.g.
#     the zero-shot soft-tau prior-mean collapse of D3 caveat 2).
# tau selection minimizes MSE in the SAME embedded space (for circular this is
# squared chord distance, monotone in angular error).
# Identity families (cheetah-vel etc.) are bit-identical to the old path.
# ---------------------------------------------------------------------------
LOG_SCALE_FAMILIES = {'walker-mass', 'hopper-mass'}
CIRCULAR_FAMILIES = {'ant-dir-custom'}


def family_space(family, manifest):
    hull = manifest.get('hull') or {}
    # E4 variants (ant-dir-n10, ...) share the base family's space
    family = base_family(family)
    if family in CIRCULAR_FAMILIES or hull.get('circular'):
        return {'kind': 'circular',
                'period': float(hull.get('period', 2 * np.pi))}
    if family in LOG_SCALE_FAMILIES or 'log_bounds' in hull:
        return {'kind': 'log', 'base': float(hull.get('log_base', 1.5))}
    return {'kind': 'identity'}


def embed_thetas(space, thetas):
    """(n, d) raw manifest thetas -> (n, d_e) analysis-space coordinates."""
    if space['kind'] == 'circular':
        ang = thetas[:, 0]
        return np.stack([np.cos(ang), np.sin(ang)], axis=1)
    if space['kind'] == 'log':
        return np.log(thetas) / np.log(space['base'])
    return thetas


def wrap_pi(a):
    return (np.asarray(a, dtype=float) + np.pi) % (2 * np.pi) - np.pi


def circ_mean_R(ang):
    """(mean angle in [0, 2pi), resultant length R in [0, 1])."""
    c, s = float(np.cos(ang).mean()), float(np.sin(ang).mean())
    return float(np.arctan2(s, c) % (2 * np.pi)), float(np.hypot(c, s))


def circ_std_from_R(R):
    return float(np.sqrt(max(-2.0 * np.log(max(R, 1e-12)), 0.0)))


def verify_heading_indices(family, data_dir, thetas, train_ids,
                           n_trajs_per_task=3):
    """ant-dir: find the raw-obs index pair whose per-task means best match
    (cos theta, sin theta) on converted deterministic expert data of the train
    tasks. Expected (13, 14) = qvel[0:2] (obs = qpos[2:] 13 dims ++ qvel 14
    dims, hullsnap/envs/ant_goal.py AntEnv._get_obs). Also reports the mean
    angular error of atan2(vy, vx) vs the target direction."""
    per_task_mean = []
    used_ids = []
    for tid in train_ids:
        with open(os.path.join(data_dir, family, f'task{tid}.pkl'), 'rb') as f:
            trajs = pickle.load(f)
        det = [t for t in trajs if t.get('deterministic', False)]
        if not det:
            det = trajs
        det = sorted(det, key=lambda t: -float(t['rewards'].sum()))[:n_trajs_per_task]
        obs = np.concatenate([t['observations'] for t in det], axis=0)
        per_task_mean.append(obs.mean(axis=0))
        used_ids.append(tid)
    per_task_mean = np.stack(per_task_mean)          # (n_train, obs_dim)
    ang = thetas[used_ids, 0]
    cos_t, sin_t = np.cos(ang), np.sin(ang)

    def corrs_vs(target):
        out = np.zeros(per_task_mean.shape[1])
        for j in range(per_task_mean.shape[1]):
            col = per_task_mean[:, j]
            if np.std(col) < 1e-9:
                continue
            out[j] = np.corrcoef(col, target)[0, 1]
        return out

    cx, cy = corrs_vs(cos_t), corrs_vs(sin_t)
    bx, by = int(np.argmax(np.abs(cx))), int(np.argmax(np.abs(cy)))
    heading = np.arctan2(per_task_mean[:, by], per_task_mean[:, bx])
    err_deg = float(np.degrees(np.abs(wrap_pi(heading - ang))).mean())
    print('heading-index verification (corr of per-task mean obs dim vs '
          'cos/sin of target direction on expert data):')
    print(f'  vx candidate obs[{bx}]: corr {cx[bx]:+.4f} '
          f'(expected 13, corr there {cx[13]:+.4f})')
    print(f'  vy candidate obs[{by}]: corr {cy[by]:+.4f} '
          f'(expected 14, corr there {cy[14]:+.4f})')
    print(f'  expert mean angular error atan2(obs[{by}], obs[{bx}]) vs theta: '
          f'{err_deg:.2f} deg')
    if (bx, by) != (13, 14):
        print(f'WARNING: best pair ({bx}, {by}) != expected (13, 14); '
              f'using ({bx}, {by})')
    if err_deg > 10.0:
        print(f'WARNING: expert heading error {err_deg:.1f} deg > 10 deg')
    return (bx, by), {'corr_cos': {int(bx): float(cx[bx]), 13: float(cx[13])},
                      'corr_sin': {int(by): float(cy[by]), 14: float(cy[14])},
                      'expert_heading_err_deg': err_deg}


def invert_one(npz_path, actors, thetas, args, space=None):
    """Per-timestep inversion of one rollout npz. Returns (per-timestep dict,
    per-episode returns df-like dict). space (family_space dict) selects the
    analysis space for soft averaging + tau selection; identity/None keeps the
    original raw-theta behavior bit-identically."""
    if space is None:
        space = {'kind': 'identity'}
    z = np.load(npz_path, allow_pickle=False)
    # optional inclusive timestep window (see header): only rows with
    # LO <= t <= HI are inverted; ep_* arrays are left whole. None = all rows.
    t_window = getattr(args, 't_window', None)
    if t_window is not None:
        lo, hi = int(t_window[0]), int(t_window[1])
        keep = (z['t'] >= lo) & (z['t'] <= hi)
        if not keep.any():
            raise ValueError(f'no timesteps with {lo} <= t <= {hi} in {npz_path}')
        print(f'  t_window [{lo}, {hi}]: {int(keep.sum())} of {len(keep)} '
              'timesteps kept')
        sel = lambda a: a[keep]  # noqa: E731
    else:
        sel = lambda a: a  # noqa: E731
    states = sel(z['states']).astype(np.float32)
    actions = sel(z['actions']).astype(np.float32)
    task_id = sel(z['task_id'])
    split = sel(z['split'])
    N = states.shape[0]
    print(f'{os.path.basename(npz_path)}: {N} timesteps, '
          f'{len(np.unique(task_id))} tasks')

    t0 = time.time()
    ea = expert_actions(actors, states, device=args.device, chunk=args.chunk)
    d2 = ((ea - actions[None, :, :]) ** 2).sum(axis=2).T  # (N, n_tasks)
    assert np.isfinite(d2).all(), 'non-finite expert action distances'
    print(f'  expert actions for {len(actors)} actors x {N} states '
          f'({time.time() - t0:.0f}s)')

    E = embed_thetas(space, thetas)                   # (n_tasks, d_e)
    hard_idx = d2.argmin(axis=1)
    theta_hard = thetas[hard_idx]                     # (N, d) raw
    e_true = E[task_id]                               # (N, d_e)
    top1_hit = hard_idx == task_id

    train_mask = split == 'train'
    if args.tau is not None:
        tau, tau_mse, med = float(args.tau), None, None
    else:
        tau, tau_mse, med = select_tau(d2, e_true, E, train_mask)
        print(f'  tau selected on train timesteps ({space["kind"]} space): '
              f'{tau:.4g} (train soft-MSE {tau_mse:.4g}, median d^2 {med:.4g})')
    e_soft = soft_theta(d2, E, tau)                   # (N, d_e)
    e_hard = E[hard_idx]                              # (N, d_e)
    if space['kind'] == 'identity':
        theta_soft = e_soft
    elif space['kind'] == 'log':
        theta_soft = space['base'] ** e_soft
    else:  # circular: raw theta = decoded angle in [0, 2pi)
        theta_soft = (np.arctan2(e_soft[:, 1], e_soft[:, 0])
                      % (2 * np.pi)).reshape(-1, 1)
    assert np.isfinite(theta_soft).all() and np.isfinite(theta_hard).all(), \
        'non-finite theta_hat'

    return {
        'task_id': task_id, 'split': split, 'episode': sel(z['episode']),
        't': sel(z['t']), 'states': states,
        'theta_hard': theta_hard, 'theta_soft': theta_soft,
        'e_hard': e_hard, 'e_soft': e_soft, 'space': space,
        'top1_hit': top1_hit, 'tau': tau,
        'ep_task_id': z['ep_task_id'], 'ep_return': z['ep_return'],
        'ep_length': (z['ep_length'] if 'ep_length' in z.files else None),
    }


def aggregate(inv, thetas, train_thetas, family, vel_idx, steady_t,
              heading_idx=None, t_window=None):
    """Per-task aggregation -> list of row dicts (CSV order preserved).

    D4 additions (documented per family_space kind, identity path unchanged):
      log:      u_* columns = per-task stats of the log-exponent series
                u = log_base(theta_hat) (slope space of the D4 tables).
      circular: theta_hat_*_mean_0/std_0 become CIRCULAR mean/std of the angle
                series (a linear mean of raw radians is meaningless across the
                0/2pi cut); resultant_* columns carry the concentration
                diagnostics; ang_err_* the circular error to the true theta;
                achieved-heading readout from the (vx, vy) obs pair.
      both:     *_epw_* columns = episode-weighted stats (per-episode means
                first, then averaged across episodes) so that fall-terminated
                short episodes (walker/hopper, variable_length_episodes) are
                not underweighted vs surviving 200-step episodes; ep_len_*
                records how variable the lengths actually were.
    """
    d = thetas.shape[1]
    space = inv.get('space', {'kind': 'identity'})
    kind = space['kind']

    def steady_mask(tv):
        # steady-state rows: t >= steady_t, or the --t_window rows (the
        # inversion inputs are already restricted to that window upstream)
        if t_window is None:
            return tv >= steady_t
        return (tv >= t_window[0]) & (tv <= t_window[1])

    rows = []
    for tid in sorted(np.unique(inv['task_id']).tolist()):
        m = inv['task_id'] == tid
        split = str(inv['split'][m][0])
        row = {
            'task_id': tid,
            'split': split,
            'n_steps': int(m.sum()),
            'n_episodes': int((inv['ep_task_id'] == tid).sum()),
            'return_mean': float(inv['ep_return'][inv['ep_task_id'] == tid].mean()),
            'hull_dist': float(hull_dist(family, thetas[tid], train_thetas)),
            'top1_hit_rate': float(inv['top1_hit'][m].mean()),
            'tau': inv['tau'],
        }
        eps = inv['episode'][m]
        ep_ids = np.unique(eps)
        lens = np.array([(eps == e).sum() for e in ep_ids])
        if kind == 'circular':
            ang_true = float(thetas[tid, 0])
            ang_soft = np.arctan2(inv['e_soft'][m, 1], inv['e_soft'][m, 0])
            ang_hard = inv['theta_hard'][m, 0]
            mu_s, R_s_step = circ_mean_R(ang_soft)
            mu_h, R_h = circ_mean_R(ang_hard)
            row['theta_0'] = ang_true
            row['theta_hat_hard_mean_0'] = mu_h
            row['theta_hat_hard_std_0'] = circ_std_from_R(R_h)
            row['theta_hat_soft_mean_0'] = mu_s
            row['theta_hat_soft_std_0'] = circ_std_from_R(R_s_step)
            row['ang_err_soft_mean_deg'] = float(np.degrees(
                np.abs(wrap_pi(ang_soft - ang_true))).mean())
            row['ang_err_hard_mean_deg'] = float(np.degrees(
                np.abs(wrap_pi(ang_hard - ang_true))).mean())
            # concentration: per-timestep soft resultant (1 = weights on one
            # direction, 0 = spread around the circle = prior-mean collapse),
            # and across-time resultant of the decoded angle series
            row['resultant_soft_step_mean'] = float(
                np.linalg.norm(inv['e_soft'][m], axis=1).mean())
            row['resultant_soft_task'] = R_s_step
            # episode-weighted circular means
            mus_s = [circ_mean_R(ang_soft[eps == e])[0] for e in ep_ids]
            mus_h = [circ_mean_R(ang_hard[eps == e])[0] for e in ep_ids]
            row['theta_hat_soft_epw_mean_0'] = circ_mean_R(np.array(mus_s))[0]
            row['theta_hat_hard_epw_mean_0'] = circ_mean_R(np.array(mus_h))[0]
            row['ang_err_soft_epw_mean_deg'] = float(np.mean([
                np.degrees(np.abs(wrap_pi(np.array(mus_s) - ang_true)))]))
            if heading_idx is not None:
                bx, by = heading_idx
                vx = inv['states'][m, bx]
                vy = inv['states'][m, by]
                st = steady_mask(inv['t'][m])
                row['achieved_heading'] = float(
                    np.arctan2(vy.sum(), vx.sum()) % (2 * np.pi))
                row['achieved_heading_steady'] = (
                    float(np.arctan2(vy[st].sum(), vx[st].sum()) % (2 * np.pi))
                    if st.any() else float('nan'))
                row['achieved_speed_mean'] = float(np.hypot(vx, vy).mean())
                row['ang_err_heading_deg'] = float(np.degrees(
                    np.abs(wrap_pi(row['achieved_heading'] - ang_true))))
        else:
            for c in range(d):
                row[f'theta_{c}'] = float(thetas[tid, c])
                row[f'theta_hat_hard_mean_{c}'] = float(inv['theta_hard'][m, c].mean())
                row[f'theta_hat_hard_std_{c}'] = float(inv['theta_hard'][m, c].std())
                row[f'theta_hat_soft_mean_{c}'] = float(inv['theta_soft'][m, c].mean())
                row[f'theta_hat_soft_std_{c}'] = float(inv['theta_soft'][m, c].std())
        if kind == 'log':
            E = embed_thetas(space, thetas)
            u_soft = inv['e_soft'][m, 0]
            u_hard = inv['e_hard'][m, 0]
            row['u_true_0'] = float(E[tid, 0])
            row['u_hat_soft_mean_0'] = float(u_soft.mean())
            row['u_hat_soft_std_0'] = float(u_soft.std())
            row['u_hat_hard_mean_0'] = float(u_hard.mean())
            row['u_hat_hard_std_0'] = float(u_hard.std())
            ep_mu_s = np.array([u_soft[eps == e].mean() for e in ep_ids])
            ep_mu_h = np.array([u_hard[eps == e].mean() for e in ep_ids])
            row['u_hat_soft_epw_mean_0'] = float(ep_mu_s.mean())
            row['u_hat_soft_epw_std_0'] = float(ep_mu_s.std())
            row['u_hat_hard_epw_mean_0'] = float(ep_mu_h.mean())
            row['u_hat_hard_epw_std_0'] = float(ep_mu_h.std())
        if kind in ('log', 'circular'):
            row['ep_len_mean'] = float(lens.mean())
            row['ep_len_min'] = int(lens.min())
        if vel_idx is not None:
            vel = inv['states'][m, vel_idx]
            steady = vel[steady_mask(inv['t'][m])]
            row['target_vel'] = float(thetas[tid, 0])
            row['achieved_vel_mean'] = float(vel.mean())
            row['achieved_vel_std'] = float(vel.std())
            row['achieved_vel_steady_mean'] = \
                float(steady.mean()) if len(steady) else float('nan')
        rows.append(row)
    return rows


def plot_saturation(per_mode_rows, family, hull_iv, out_png, run_name):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    modes = list(per_mode_rows.keys())
    has_vel = 'achieved_vel_mean' in next(iter(per_mode_rows.values()))[0]
    is_1d = 'theta_hat_soft_mean_0' in per_mode_rows[modes[0]][0] and \
        'theta_1' not in per_mode_rows[modes[0]][0]
    ncols = 2 if (is_1d and has_vel) else 1
    fig, axes = plt.subplots(len(modes), ncols,
                             figsize=(6.4 * ncols, 4.6 * len(modes)),
                             squeeze=False)
    for r, mode in enumerate(modes):
        rows = sorted(per_mode_rows[mode], key=lambda x: x.get('theta_0', 0))
        if is_1d:
            x = np.array([w['theta_0'] for w in rows])
            soft = np.array([w['theta_hat_soft_mean_0'] for w in rows])
            soft_sd = np.array([w['theta_hat_soft_std_0'] for w in rows])
            hard = np.array([w['theta_hat_hard_mean_0'] for w in rows])
            hard_sd = np.array([w['theta_hat_hard_std_0'] for w in rows])
            ax = axes[r][0]
            lo, hi = (hull_iv if hull_iv else (x.min(), x.max()))
            ax.axvspan(lo, hi, color=C_BAND, alpha=0.4, lw=0,
                       label=f'train hull [{lo:g}, {hi:g}]')
            span = [min(x.min(), lo) - 0.1, max(x.max(), hi) + 0.1]
            ax.plot(span, span, ls=':', c=C_NEUTRAL, lw=1.5, label='identity')
            ax.errorbar(x, soft, yerr=soft_sd, c=C_SOFT, marker='o', ms=5,
                        lw=2, capsize=3, label='soft theta_hat (mean +- std)')
            ax.errorbar(x, hard, yerr=hard_sd, c=C_HARD, marker='s', ms=5,
                        lw=2, ls='--', capsize=3,
                        label='hard theta_hat (mean +- std)')
            ax.set_xlabel('task parameter theta (target velocity)')
            ax.set_ylabel('inverted theta_hat')
            ax.set_title(f'{family} action-inversion \u2014 {mode}')
            ax.grid(alpha=0.25, lw=0.5)
            ax.legend(frameon=False, fontsize=8)
            if has_vel:
                av = np.array([w['achieved_vel_steady_mean'] for w in rows])
                av_all = np.array([w['achieved_vel_mean'] for w in rows])
                av_sd = np.array([w['achieved_vel_std'] for w in rows])
                ax = axes[r][1]
                ax.axvspan(lo, hi, color=C_BAND, alpha=0.4, lw=0,
                           label=f'train hull [{lo:g}, {hi:g}]')
                ax.plot(span, span, ls=':', c=C_NEUTRAL, lw=1.5,
                        label='identity')
                ax.errorbar(x, av_all, yerr=av_sd, c=C_VEL, marker='^', ms=5,
                            lw=2, capsize=3,
                            label='achieved vel, full ep (mean +- std)')
                ax.plot(x, av, c=C_VEL, marker='v', ms=5, lw=1.2, ls='--',
                        label='achieved vel, steady (t >= steady_t)')
                ax.set_xlabel('task parameter theta (target velocity)')
                ax.set_ylabel('achieved forward velocity')
                ax.set_title(f'direct velocity readout \u2014 {mode}')
                ax.grid(alpha=0.25, lw=0.5)
                ax.legend(frameon=False, fontsize=8)
        else:
            # generic d>1 fallback: theta_hat error norm vs hull distance
            ax = axes[r][0]
            d = sum(1 for k in rows[0] if k.startswith('theta_')
                    and k[6:].isdigit())
            hd = np.array([w['hull_dist'] for w in rows])
            err_soft = np.array([np.linalg.norm(
                [w[f'theta_hat_soft_mean_{c}'] - w[f'theta_{c}']
                 for c in range(d)]) for w in rows])
            err_hard = np.array([np.linalg.norm(
                [w[f'theta_hat_hard_mean_{c}'] - w[f'theta_{c}']
                 for c in range(d)]) for w in rows])
            ax.plot(hd, err_soft, 'o', c=C_SOFT, ms=6, label='soft ||error||')
            ax.plot(hd, err_hard, 's', c=C_HARD, ms=6, label='hard ||error||')
            ax.set_xlabel('hull distance')
            ax.set_ylabel('||theta_hat - theta||')
            ax.set_title(f'{family} action-inversion \u2014 {mode}')
            ax.grid(alpha=0.25, lw=0.5)
            ax.legend(frameon=False, fontsize=8)
    fig.suptitle(f'run {run_name}', fontsize=10)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f'wrote {out_png}')


def main(args):
    fam = args.family
    fam_dir = os.path.join(args.data_dir, fam)
    with open(os.path.join(fam_dir, 'manifest.json')) as f:
        manifest = json.load(f)
    thetas = thetas_from_manifest(manifest)
    splits = load_manifest_splits(manifest)
    train_thetas = train_thetas_from_manifest(manifest)
    hull_iv = hull_interval_from_manifest(manifest)
    obs_dim, act_dim = int(manifest['obs_dim']), int(manifest['act_dim'])
    n_tasks = int(manifest.get('n_tasks', 40))

    # None = auto-resolve (hullsnap.experts.family_root); materialize it here
    # because the eval-CSV sanity reader needs a concrete path too
    if args.src_root is None:
        from hullsnap.experts import family_root
        args.src_root = family_root(fam)
    print(f'loading {n_tasks} expert actors for {fam} from {args.src_root} '
          f'(step {args.actor_step or ACTOR_STEPS[fam]})...')
    actors = load_all_actors(fam, obs_dim, act_dim, n_tasks=n_tasks,
                             src_root=args.src_root, step=args.actor_step,
                             device=args.device)
    print(f'loaded {len(actors)} actors')

    sanity = None
    if not args.skip_sanity:
        sanity = sanity_check_actor(fam, actors, args.sanity_task,
                                    args.sanity_episodes, args.src_root)

    vel_idx, vel_corrs = None, None
    if base_family(fam) == 'cheetah-vel-custom':   # incl. cheetah-vel-n10/-n39
        if args.vel_obs_index is not None:
            vel_idx = args.vel_obs_index
        else:
            vel_idx, vel_corrs = verify_velocity_index(
                fam, args.data_dir, thetas, splits['train'])

    space = family_space(fam, manifest)
    print(f'analysis space for {fam}: {space}')
    heading_idx, heading_info = None, None
    if space['kind'] == 'circular':
        if args.heading_obs_indices is not None:
            heading_idx = tuple(int(x) for x in
                                args.heading_obs_indices.split(','))
        else:
            heading_idx, heading_info = verify_heading_indices(
                fam, args.data_dir, thetas, splits['train'])

    if args.t_window is not None and args.t_window[0] > args.t_window[1]:
        raise ValueError(f'--t_window LO HI needs LO <= HI, got {args.t_window}')
    suffix = (f'_t{args.t_window[0]}-{args.t_window[1]}'
              if args.t_window is not None else '')

    files = collect_rollout_files(args.rollouts)
    run_name = args.run_name
    if run_name is None:
        base = os.path.basename(os.path.dirname(os.path.abspath(files[0])))
        run_name = base[len('rollouts_'):] if base.startswith('rollouts_') else base

    per_mode_rows = {}
    taus = {}
    for path in files:
        mode = mode_of_file(path)
        inv = invert_one(path, actors, thetas, args, space=space)
        taus[mode] = inv['tau']
        per_mode_rows[mode] = aggregate(inv, thetas, train_thetas, fam,
                                        vel_idx, args.steady_t,
                                        heading_idx=heading_idx,
                                        t_window=args.t_window)
        tr = [r for r in per_mode_rows[mode] if r['split'] == 'train']
        if tr:
            hit = float(np.mean([r['top1_hit_rate'] for r in tr]))
            print(f'  [{mode}] train-task top-1 identification hit-rate: {hit:.3f}')

    out_dir = os.path.join(args.out_root, fam)
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, f'inversion_{run_name}{suffix}.csv')
    fields = ['family', 'run', 'mode'] + list(
        next(iter(per_mode_rows.values()))[0].keys())
    with open(csv_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for mode, rows in per_mode_rows.items():
            for r in rows:
                w.writerow({'family': fam, 'run': run_name, 'mode': mode, **r})
    print(f'wrote {csv_path}')

    png_path = os.path.join(out_dir, f'saturation_{run_name}{suffix}.png')
    plot_saturation(per_mode_rows, fam, hull_iv, png_path, run_name)

    json_path = os.path.join(out_dir, f'inversion_{run_name}{suffix}.json')
    with open(json_path, 'w') as f:
        json.dump({
            'family': fam, 'run': run_name,
            'rollout_files': [os.path.abspath(p) for p in files],
            'actor_step': args.actor_step or ACTOR_STEPS[fam],
            'tau_per_mode': taus,
            'steady_t': args.steady_t,
            't_window': (list(args.t_window) if args.t_window is not None
                         else None),
            'velocity_obs_index': vel_idx,
            'velocity_index_corrs': vel_corrs,
            'analysis_space': space,
            'heading_obs_indices': heading_idx,
            'heading_index_verification': heading_info,
            'sanity_check': sanity,
        }, f, indent=2)
    print(f'wrote {json_path}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--family', type=str, required=True,
                        )
    parser.add_argument('--rollouts', type=str, nargs='+', required=True,
                        help='rollout npz file(s) and/or rollouts_<run> dir(s)')
    parser.add_argument('--run_name', type=str, default=None,
                        help='output suffix; default from the rollouts dir name')
    parser.add_argument('--data_dir', type=str,
                        default=os.environ.get('HULLSNAP_DATASETS', 'data'))
    parser.add_argument('--src_root', type=str, default=None,
                        help='SAC snapshot root; default = auto-resolve via '
                             'hullsnap.experts.SRC_ROOT_CANDIDATES')
    parser.add_argument('--out_root', type=str,
                        default=os.environ.get('HULLSNAP_RESULTS', 'results'))
    parser.add_argument('--device', type=str, default='cpu')
    parser.add_argument('--chunk', type=int, default=8192)
    parser.add_argument('--tau', type=float, default=None,
                        help='softmax temperature; default: grid-selected on '
                             'train-task timesteps')
    parser.add_argument('--actor_step', type=int, default=None,
                        help='expert snapshot step; default per-family final')
    parser.add_argument('--steady_t', type=int, default=100,
                        help='timestep from which achieved velocity counts as '
                             'steady-state')
    parser.add_argument('--t_window', type=int, nargs=2, default=None,
                        metavar=('LO', 'HI'),
                        help='inclusive timestep window: invert and aggregate '
                             'only rows with LO <= t <= HI (e.g. 0 4 = first '
                             'five steps); replaces the t >= steady_t steady '
                             'aggregation and appends _t{LO}-{HI} to the '
                             'output names. Default: all timesteps')
    parser.add_argument('--vel_obs_index', type=int, default=None,
                        help='override the verified achieved-velocity obs index')
    parser.add_argument('--heading_obs_indices', type=str, default=None,
                        help='ant-dir: override the verified (vx, vy) obs '
                             'index pair, e.g. "13,14"')
    parser.add_argument('--skip_sanity', action='store_true', default=False)
    parser.add_argument('--sanity_task', type=int, default=0)
    parser.add_argument('--sanity_episodes', type=int, default=3)
    main(parser.parse_args())

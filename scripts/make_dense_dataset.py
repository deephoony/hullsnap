# E4: "does hull-snap depend on the NUMBER of training
# tasks?"  Build cheetah-vel-n39, a RELABELED variant of cheetah-vel-custom
# that adds 19 virtual TRAINING tasks at the in-hull MIDPOINTS between
# consecutive training velocities (theta 1.15, 1.25, ..., 2.95; ids 40..58),
# leaving every original task file untouched (hardlinked) and the hull
# [1.1, 3.0] unchanged. Twin of scripts/make_widened_dataset.py (D5), which
# added virtual tasks ABOVE the hull; the construction is identical:
#
#     r_t = -|v_t - theta| - 0.05 ||a_t||^2
# so from a stored transition the forward velocity v_t is recovered exactly
# (MuJoCo replay of the stored (state, action); every replayed step is asserted
# to reproduce the stored reward to --replay_tol) and the reward / rtg can be
# recomputed for ANY target theta' with zero model error.
#
#   * virtual task theta_v gets ALL trajectories of ONE source task, the real
#     TRAIN task (ids 10..29 only) whose theta is nearest to theta_v. Every
#     midpoint is mathematically equidistant from its two neighbors, so ties
#     are made exact (distances rounded to 1e-9 before argmin) and resolved to
#     the LOWER id, i.e. theta_v = theta_k + 0.05 is sourced from task k.
#     (The raw float argmin of make_widened_dataset.py would pick a side by
#     floating-point noise; the documented rule is "ties -> lower id".)
#   * rewards and rtg are recomputed exactly for theta_v.
#   * prompts for the virtual tasks: the unchanged scripts/make_prompt_bank.py
#     rule applied to the relabeled trajectories (top-3 relabeled return among
#     the deterministic ones) -- verified here against the base prompt bank by
#     re-deriving one real task's prompts with the same code.
#   * expert return (= rtg target) of a virtual task: linear interpolation in
#     theta between the bracketing real tasks' expert returns.
#   * ids 0..39 (task*.pkl, prompt_task*.pkl) hardlinked verbatim; the
#     expert_relabel/ cache of the 20 real train tasks is hardlinked too, but
#     the virtual tasks have NO expert actor, so mini-DPT (expert relabel) is
#     not supported on this variant -- Prompt-DT only (as for cheetah-vel-widened).
#
# Splits: train = 10..29 + 40..58 (39 tasks), moderate / extreme unchanged.
# Env: hullsnap/envs/half_cheetah_vel.py:HalfCheetahVelEnvDense (task list
# asserted below), reached through hullsnap.envs.make_env('cheetah-vel-n39').
#
#   export LD_LIBRARY_PATH=$HOME/.mujoco/mujoco210/bin:/usr/lib/nvidia \
#          MUJOCO_PY_MUJOCO_PATH=$HOME/.mujoco/mujoco210
#   python scripts/make_dense_dataset.py --workers 12
import argparse
import json
import os
import pickle
import shutil
import sys
import time
from multiprocessing import Pool

import numpy as np

HULLSNAP_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if HULLSNAP_ROOT not in sys.path:
    sys.path.insert(0, HULLSNAP_ROOT)

from hullsnap.data_common import base_family, dump_pkl_atomic, rtg_of  # noqa: E402

SRC_FAMILY = 'cheetah-vel-custom'
DST_FAMILY = 'cheetah-vel-n39'
OUT_ROOT = os.environ.get('HULLSNAP_DATASETS', 'data')
CTRL_COEF = 0.05
# relabel sources: the real TRAIN tasks only (hull 1.1..3.0); no held-out
# task's behavior may leak into training
SOURCE_IDS = list(range(10, 30))
TIE_DECIMALS = 9


def replay_task(job):
    """Exact per-step forward velocity of every trajectory of one source task,
    by MuJoCo replay of the stored (state, action). Asserts the replayed reward
    reproduces the stored reward. (verbatim make_widened_dataset.replay_task)"""
    tid, src_dir, tol = job
    from hullsnap.envs import make_env
    env = make_env(SRC_FAMILY, tid)
    inner = env._wrapped_env
    with open(os.path.join(src_dir, 'task%d.pkl' % tid), 'rb') as f:
        trajs = pickle.load(f)
    vs = []
    max_err = 0.0
    n = 0
    for tr in trajs:
        obs = tr['observations'].astype(np.float64)
        act = tr['actions'].astype(np.float64)
        rew = tr['rewards'].astype(np.float64)
        v = np.empty(len(rew), dtype=np.float64)
        for t in range(len(rew)):
            inner.set_state(np.concatenate([[0.0], obs[t, 0:8]]), obs[t, 8:17])
            _, r, _, _ = env.step(act[t])
            v[t] = float(inner.sim.data.qpos[0]) / inner.dt
            err = abs(float(r) - rew[t])
            max_err = max(max_err, err)
            n += 1
        assert max_err <= tol, 'task %d: replay reward error %.3e > %.3e' \
            % (tid, max_err, tol)
        vs.append(v)
    return tid, vs, max_err, n


def relabel(traj, v, theta_v, new_tid, src_tid):
    # verbatim make_widened_dataset.relabel
    a = traj['actions'].astype(np.float64)
    ctrl = CTRL_COEF * np.sum(a ** 2, axis=1)
    rew = (-np.abs(v - theta_v) - ctrl).astype(np.float32)
    out = dict(traj)
    out['rewards'] = rew
    out['rtg'] = rtg_of(rew)
    out['task_id'] = new_tid
    out['theta'] = np.asarray([theta_v], dtype=np.float32)
    out['mode'] = 'train'
    out['source'] = 'relabel(task%d/%s)' % (src_tid, traj['source'])
    out['relabeled_from_task'] = src_tid
    out.pop('norm_observations', None)
    return out


def prompt_bank_rule(trajectories, n_prompts):
    """scripts/make_prompt_bank.py rule, verbatim: top-n_prompts return among
    the deterministic trajectories (all trajectories if fewer than n_prompts
    are deterministic)."""
    det = [t for t in trajectories if t['deterministic']]
    pool = det if len(det) >= n_prompts else trajectories
    pool = sorted(pool, key=lambda t: float(t['rewards'].sum()), reverse=True)
    prompts = pool[:n_prompts]
    assert len(prompts) == n_prompts
    return prompts


def bank_entry(prompts):
    return {
        'deterministic': [bool(t['deterministic']) for t in prompts],
        'sources': [t['source'] for t in prompts],
        'returns': [float(t['rewards'].sum()) for t in prompts],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out_root', default=OUT_ROOT)
    ap.add_argument('--replay_tol', type=float, default=1e-4)
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--no_link', action='store_true', default=False,
                    help='copy instead of hardlinking the untouched originals')
    args = ap.parse_args()
    args.workers = max(1, min(args.workers, 12))

    assert base_family(DST_FAMILY) == SRC_FAMILY
    src_dir = os.path.join(args.out_root, SRC_FAMILY)
    dst_dir = os.path.join(args.out_root, DST_FAMILY)
    os.makedirs(dst_dir, exist_ok=True)

    with open(os.path.join(src_dir, 'manifest.json')) as f:
        src_manifest = json.load(f)
    with open(os.path.join(src_dir, 'meta.json')) as f:
        src_meta = json.load(f)
    with open(os.path.join(src_dir, 'prompt_bank.json')) as f:
        src_bank = json.load(f)
    n_prompts = int(src_bank['n_prompts'])
    theta_src = np.asarray(src_manifest['theta'], dtype=np.float64).reshape(-1)
    n_src = int(src_manifest['n_tasks'])
    assert n_src == 40
    base_modes = {k: [int(i) for i in v] for k, v in src_manifest['task_modes'].items()}
    assert base_modes['train'] == SOURCE_IDS
    hull_lo, hull_hi = [float(x) for x in src_manifest['hull']['bounds']]

    # ---- task list, verified against the env class (make_meta.py convention)
    from hullsnap.envs.half_cheetah_vel import (HalfCheetahVelEnvDense,
                                                VIRTUAL_MIDPOINTS)
    env_tasks = HalfCheetahVelEnvDense.sample_tasks(
        HalfCheetahVelEnvDense.__new__(HalfCheetahVelEnvDense))
    theta_all = np.asarray([t['velocity'] for t in env_tasks], dtype=np.float64)
    assert np.allclose(theta_all[:40], theta_src, atol=1e-12)
    assert np.allclose(theta_all[40:], VIRTUAL_MIDPOINTS, atol=1e-12)
    expected = [1.15 + 0.1 * k for k in range(19)]
    assert len(VIRTUAL_MIDPOINTS) == 19 and np.allclose(theta_all[40:], expected, atol=1e-9)
    n_tasks = len(theta_all)
    virtual_ids = list(range(40, n_tasks))
    # every virtual theta is strictly inside the (unchanged) hull, at a midpoint
    for vid in virtual_ids:
        tv = theta_all[vid]
        assert hull_lo < tv < hull_hi, (vid, tv)
        gaps = np.round(np.abs(theta_src[SOURCE_IDS] - tv), TIE_DECIMALS)
        assert np.sum(gaps == gaps.min()) == 2 and abs(gaps.min() - 0.05) < 1e-9, \
            (vid, tv, gaps.min())

    task_modes = {
        'train': list(SOURCE_IDS) + virtual_ids,
        'moderate': base_modes['moderate'],
        'extreme': base_modes['extreme'],
    }

    # ---- source assignment: nearest real TRAIN task, exact ties -> lower id --
    src_of = {}
    cand = np.asarray(SOURCE_IDS)
    for vid in virtual_ids:
        tv = theta_all[vid]
        d = np.round(np.abs(theta_src[cand] - tv), TIE_DECIMALS)
        src_of[vid] = int(cand[int(np.argmin(d))])   # argmin -> lowest id on ties
        assert theta_src[src_of[vid]] < tv < theta_src[src_of[vid] + 1] + 1e-12
    need = sorted(set(src_of.values()))
    print('virtual tasks: ' + ', '.join(
        'id%d theta %.2f <- task%d (theta %.2f)'
        % (vid, theta_all[vid], src_of[vid], theta_src[src_of[vid]])
        for vid in virtual_ids))
    print('relabel sources: %s (%d tasks, theta %.1f..%.1f)'
          % (need, len(need), theta_src[min(need)], theta_src[max(need)]))
    assert set(need) <= set(SOURCE_IDS)

    # ---- prompt-bank rule self-check on one REAL task (must reproduce the base)
    chk = need[0]
    with open(os.path.join(src_dir, 'task%d.pkl' % chk), 'rb') as f:
        chk_trajs = pickle.load(f)
    chk_entry = bank_entry(prompt_bank_rule(chk_trajs, n_prompts))
    ref = src_bank['per_task'][str(chk)]
    assert chk_entry['sources'] == ref['sources'] and \
        np.allclose(chk_entry['returns'], ref['returns']), (chk_entry, ref)
    with open(os.path.join(src_dir, 'prompt_task%d.pkl' % chk), 'rb') as f:
        ref_prompts = pickle.load(f)
    assert [t['source'] for t in ref_prompts] == ref['sources']
    print('[prompt rule] re-derived task %d prompts == base prompt bank (%s)'
          % (chk, ref['sources']))
    del chk_trajs, ref_prompts

    # ---- MuJoCo replay for the exact per-step velocity ---------------------
    t0 = time.time()
    jobs = [(tid, src_dir, args.replay_tol) for tid in need]
    if args.workers > 1:
        with Pool(min(args.workers, len(jobs))) as pool:
            res = list(pool.imap_unordered(replay_task, jobs))
    else:
        res = [replay_task(j) for j in jobs]
    vcache = {tid: vs for tid, vs, _, _ in res}
    replay_stats = {str(tid): {'max_reward_abs_err': float(e), 'n_steps': int(n)}
                    for tid, _, e, n in sorted(res)}
    total_steps = sum(n for _, _, _, n in res)
    worst = max(e for _, _, e, _ in res)
    print('[replay] %d source tasks, %d steps, worst |r_replay - r_stored| = %.3e '
          '(%.0f s)' % (len(need), total_steps, worst, time.time() - t0))

    # ---- write the virtual task files + their prompt banks -----------------
    virtual_info = {}
    bank_info = {k: dict(v) for k, v in src_bank['per_task'].items()}
    for vid in virtual_ids:
        stid = src_of[vid]
        tv = float(theta_all[vid])
        with open(os.path.join(src_dir, 'task%d.pkl' % stid), 'rb') as f:
            trajs = pickle.load(f)
        vs = vcache[stid]
        assert len(vs) == len(trajs)
        out = [relabel(tr, v, tv, vid, stid) for tr, v in zip(trajs, vs)]
        rets = np.array([float(t['rewards'].sum()) for t in out])
        best = int(np.argmax(rets))
        v_best = float(np.mean(vs[best][100:]))
        dump_pkl_atomic(out, os.path.join(dst_dir, 'task%d.pkl' % vid))
        prompts = prompt_bank_rule(out, n_prompts)
        dump_pkl_atomic(prompts, os.path.join(dst_dir, 'prompt_task%d.pkl' % vid))
        bank_info[str(vid)] = bank_entry(prompts)
        virtual_info[str(vid)] = {
            'theta': tv,
            'source_task': stid,
            'source_theta': float(theta_src[stid]),
            'n_traj': len(out),
            'n_det': int(sum(bool(t['deterministic']) for t in out)),
            'return_min': float(rets.min()),
            'return_max': float(rets.max()),
            'return_mean': float(rets.mean()),
            'best_traj_steady_velocity': v_best,
            'prompt_sources': bank_info[str(vid)]['sources'],
            'prompt_returns': bank_info[str(vid)]['returns'],
        }
        print('task %2d (theta %.2f, from task%d): %d trj, return [%.1f, %.1f] '
              'mean %.1f, best-traj v(t>=100) %.3f, prompts %s'
              % (vid, tv, stid, len(out), rets.min(), rets.max(), rets.mean(),
                 v_best, [round(r, 1) for r in bank_info[str(vid)]['returns']]))
    with open(os.path.join(dst_dir, 'prompt_bank.json'), 'w') as f:
        json.dump({'n_prompts': n_prompts, 'per_task': bank_info,
                   'note': 'ids 0-39 copied from %s; ids 40-58 built here by '
                           'the same make_prompt_bank.py rule on the relabeled '
                           'trajectories' % SRC_FAMILY}, f, indent=2)

    # ---- link the untouched originals (+ expert-relabel cache of real tasks) -
    counts = {'link': 0, 'copy': 0, 'kept': 0}

    def link_or_copy(s, d):
        if os.path.exists(d):
            if os.path.samefile(s, d):
                counts['kept'] += 1
                return
            os.remove(d)
        if not args.no_link:
            try:
                os.link(s, d)
                counts['link'] += 1
                return
            except OSError:
                pass
        shutil.copyfile(s, d)
        counts['copy'] += 1

    for tid in range(n_src):
        for pat in ('task%d.pkl', 'prompt_task%d.pkl'):
            link_or_copy(os.path.join(src_dir, pat % tid), os.path.join(dst_dir, pat % tid))
    rl_src = os.path.join(src_dir, 'expert_relabel')
    n_relabel = 0
    if os.path.isdir(rl_src):
        rl_dst = os.path.join(dst_dir, 'expert_relabel')
        os.makedirs(rl_dst, exist_ok=True)
        for name in sorted(os.listdir(rl_src)):
            link_or_copy(os.path.join(rl_src, name), os.path.join(rl_dst, name))
            n_relabel += 1
    shutil.copyfile(os.path.join(src_dir, 'conversion.json'),
                    os.path.join(dst_dir, 'conversion.json'))
    print('[link] %d original task/prompt files + %d expert_relabel files: %s'
          % (2 * n_src, n_relabel, counts))

    # ---- manifest ----------------------------------------------------------
    manifest = dict(src_manifest)
    manifest.update({
        'family': DST_FAMILY,
        'env_name': DST_FAMILY,
        'env_source': 'hullsnap/envs/half_cheetah_vel.py:HalfCheetahVelEnvDense',
        'n_tasks': n_tasks,
        'theta': theta_all.reshape(-1, 1).tolist(),
        'theta_formula': (
            'theta[i] = np.linspace(0.1, 4.0, 40)[i] for i < 40 (identical to '
            'cheetah-vel-custom); theta[40+k] = 1.15 + 0.1*k, k = 0..18 '
            '(VIRTUAL in-hull midpoint training tasks, relabeled data only) '
            '[verified against HalfCheetahVelEnvDense.sample_tasks]'),
        'task_modes': task_modes,
        # band_boundaries and hull are UNCHANGED: the virtual tasks lie strictly
        # inside [1.1, 3.0]
        'band_boundaries': src_manifest['band_boundaries'],
        'hull': dict(src_manifest['hull']),
        'derived_from': {
            'family': SRC_FAMILY,
            'dir': src_dir,
            'rule': 'E4 task-count DENSE variant: 20 real hull tasks + 19 virtual '
                    'midpoint tasks = 39 training tasks on the unchanged hull',
            'original_task_files': 'ids 0-39 hardlinked verbatim (task*.pkl, '
                                   'prompt_task*.pkl, expert_relabel/*), '
                                   'byte-identical',
        },
        'virtual_tasks': {
            'ids': virtual_ids,
            'thetas': [float(theta_all[i]) for i in virtual_ids],
            'grid': 'theta = 1.15 : 0.10 : 2.95 (19 tasks), the midpoints between '
                    'consecutive real training velocities inside the hull',
            'construction': 'ALL trajectories of the nearest real TRAIN source '
                            'task (ids 10-29 only) with rewards/rtg recomputed '
                            'exactly for the virtual theta',
            'source_rule': 'nearest theta among ids 10-29; every midpoint is '
                           'equidistant from two neighbours, ties made exact '
                           '(|dtheta| rounded to 1e-%d) and resolved to the LOWER '
                           'id, i.e. theta_k + 0.05 <- task k' % TIE_DECIMALS,
            'reward_identity': 'r = -|v - theta| - %.3f * ||a||^2, v from an '
                               'exact MuJoCo replay of the stored transition'
                               % CTRL_COEF,
            'prompt_rule': 'scripts/make_prompt_bank.py rule on the relabeled '
                           'trajectories (top-%d relabeled return among the '
                           'deterministic ones)' % n_prompts,
            'expert_return_rule': 'linear interpolation in theta between the '
                                  'bracketing real tasks (meta.json per_task)',
            'expert_actor': 'NONE for virtual tasks: mini-DPT expert relabel is '
                            'not supported on this variant (Prompt-DT only)',
            'source_task_of': {str(k): v for k, v in src_of.items()},
            'per_task': virtual_info,
            'replay_check': {'tolerance': args.replay_tol,
                             'worst_reward_abs_err': float(worst),
                             'n_steps': int(total_steps),
                             'per_source_task': replay_stats},
        },
        'built_at': time.strftime('%Y-%m-%d %H:%M:%S'),
    })
    with open(os.path.join(dst_dir, 'manifest.json'), 'w') as f:
        json.dump(manifest, f, indent=2)
    np.save(os.path.join(dst_dir, 'theta.npy'), theta_all.reshape(-1, 1))

    # ---- meta (same rule as make_meta.py: state stats over TRAIN tasks) -----
    obs_dim = int(src_manifest['obs_dim'])
    obs_sum = np.zeros(obs_dim, dtype=np.float64)
    obs_sq = np.zeros(obs_dim, dtype=np.float64)
    n_steps = 0
    for i in task_modes['train']:
        with open(os.path.join(dst_dir, 'task%d.pkl' % i), 'rb') as f:
            trajs = pickle.load(f)
        for tr in trajs:
            o = tr['observations'].astype(np.float64)
            obs_sum += o.sum(axis=0)
            obs_sq += (o ** 2).sum(axis=0)
            n_steps += len(o)
    state_mean = obs_sum / n_steps
    state_std = np.sqrt(np.maximum(obs_sq / n_steps - state_mean ** 2, 0.0)) + 1e-6
    old_mean = np.asarray(src_meta['state_mean'], dtype=np.float64)
    old_std = np.asarray(src_meta['state_std'], dtype=np.float64)
    drift = float(np.max(np.abs(state_mean - old_mean) / old_std))
    print('[meta] state stats over %d train tasks (%d steps); max |dmean|/std '
          'vs the base = %.4f' % (len(task_modes['train']), n_steps, drift))

    per_task = {k: dict(v) for k, v in src_meta['per_task'].items()}
    exp = np.asarray([src_meta['per_task'][str(i)]['expert_return']
                      for i in range(n_src)], dtype=np.float64)
    for vid in virtual_ids:
        tv = float(theta_all[vid])
        er = float(np.interp(tv, theta_src, exp))
        info = virtual_info[str(vid)]
        per_task[str(vid)] = {
            'expert_return': er,
            'expert_return_source': 'linear interpolation in theta between the '
                                    'bracketing real tasks (virtual task)',
            'dataset_return_min': info['return_min'],
            'dataset_return_max': info['return_max'],
            'dataset_return_mean': info['return_mean'],
            'n_traj': info['n_traj'],
            'n_det': info['n_det'],
            'virtual': True,
        }
    train_targets = [per_task[str(i)]['expert_return'] for i in task_modes['train']]
    meta = dict(src_meta)
    meta.update({
        'family': DST_FAMILY,
        'task_modes': task_modes,
        'state_mean': state_mean.tolist(),
        'state_std': state_std.tolist(),
        'state_stats_train_tasks': task_modes['train'],
        'state_stats_n_steps': n_steps,
        'state_stats_max_mean_drift_vs_base_in_base_std': drift,
        'base_state_mean': src_meta['state_mean'],
        'base_state_std': src_meta['state_std'],
        'rtg_scale': float(src_meta['rtg_scale']),
        'rtg_scale_source': 'inherited from %s (plan-fixed 500)' % SRC_FAMILY,
        'rtg_target_per_task': {k: v['expert_return'] for k, v in per_task.items()},
        'rtg_target_train_mean': float(np.mean(train_targets)),
        'per_task': per_task,
        'derived_from': SRC_FAMILY,
    })
    with open(os.path.join(dst_dir, 'meta.json'), 'w') as f:
        json.dump(meta, f, indent=2)
    print('[meta] wrote %s (rtg_scale %.0f, train target mean %.4f over %d tasks; '
          'base %.4f over 20)'
          % (os.path.join(dst_dir, 'meta.json'), meta['rtg_scale'],
             meta['rtg_target_train_mean'], len(train_targets),
             src_meta['rtg_target_train_mean']))


if __name__ == '__main__':
    main()

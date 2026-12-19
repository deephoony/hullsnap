# E4: "does hull-snap depend on the NUMBER of training
# tasks?"  Build <base>-n10, a SUBSET variant of a converted family that keeps
# every task file byte-identical (hardlinks into the base directory) and only
# changes the split assignment and the train-task-derived meta statistics:
#
#   train    = [10, 12, 14, 16, 18, 21, 23, 25, 27, 29]  10 of the 20 hull tasks.
#              Both hull endpoints (ids 10 and 29) are kept ON PURPOSE, so the
#              hull [theta_10, theta_29] and the moderate/extreme hull-distance
#              bands are exactly those of the base family.
#   heldin   = [11, 13, 15, 17, 19, 20, 22, 24, 26, 28]  NEW split: the dropped
#              in-hull tasks, evaluated as a genuine held-out INTERPOLATION
#              test (nearest-train lookup predicts a staircase, slope ~0 at the
#              midpoints; a continuous estimate predicts slope ~1).
#   moderate / extreme  unchanged from the base manifest.
#
# Files: task{i}.pkl + prompt_task{i}.pkl for ALL ids hardlinked (fallback
# copy), expert_relabel/* (mini-DPT label cache, keyed by task id + actor step,
# independent of the split assignment) hardlinked, prompt_bank.json /
# conversion.json / theta.npy copied. manifest.json = base + new family name,
# 4-split task_modes and a derived_from block. meta.json = base + state_mean /
# state_std / rtg_target_train_mean recomputed over the 10 train tasks with the
# make_meta.py formula (same as scripts/make_widened_dataset.py); the
# descriptive state_stats_* fields follow, everything else is copied.
#
# Family-name plumbing: hullsnap.data_common.base_family maps '<x>-n10' back to
# the base family for env construction, the SAC expert bank, task_metric and
# the inversion analysis space.
#
#   python scripts/make_subset_dataset.py --base cheetah-vel-custom
#   python scripts/make_subset_dataset.py --base ant-dir-custom
import argparse
import json
import os
import pickle
import shutil
import sys
import time

import numpy as np

HULLSNAP_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if HULLSNAP_ROOT not in sys.path:
    sys.path.insert(0, HULLSNAP_ROOT)

from hullsnap.data_common import base_family, resolve_family  # noqa: E402

OUT_ROOT = os.environ.get('HULLSNAP_DATASETS', 'data')
TRAIN_IDS = [10, 12, 14, 16, 18, 21, 23, 25, 27, 29]
HELDIN_IDS = [11, 13, 15, 17, 19, 20, 22, 24, 26, 28]


def default_dst(base):
    # cheetah-vel-custom -> cheetah-vel-n10, ant-dir-custom -> ant-dir-n10,
    # hopper-mass -> hopper-mass-n10 (base_family inverts this via the aliases)
    stem = base[:-len('-custom')] if base.endswith('-custom') else base
    dst = stem + '-n10'
    assert base_family(dst) == base, (dst, base_family(dst))
    return dst


def link_or_copy(src, dst, link=True):
    """hardlink src -> dst (fallback: copy). Returns 'link' | 'copy' | 'kept'."""
    if os.path.exists(dst):
        if os.path.samefile(src, dst):
            return 'kept'
        os.remove(dst)
    if link:
        try:
            os.link(src, dst)
            return 'link'
        except OSError:
            pass
    shutil.copyfile(src, dst)
    return 'copy'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', required=True, help='base family, e.g. cheetah-vel-custom')
    ap.add_argument('--dst', default=None, help='variant name (default <base-stem>-n10)')
    ap.add_argument('--out_root', default=OUT_ROOT)
    ap.add_argument('--no_link', action='store_true', default=False,
                    help='copy instead of hardlinking the task files')
    args = ap.parse_args()

    base = resolve_family(args.base)
    dst_family = args.dst or default_dst(base)
    assert base_family(dst_family) == base, \
        f'{dst_family!r} does not resolve to {base!r} via base_family()'
    src_dir = os.path.join(args.out_root, base)
    dst_dir = os.path.join(args.out_root, dst_family)
    assert os.path.isdir(src_dir), src_dir
    assert os.path.realpath(src_dir) != os.path.realpath(dst_dir)
    os.makedirs(dst_dir, exist_ok=True)

    with open(os.path.join(src_dir, 'manifest.json')) as f:
        src_manifest = json.load(f)
    with open(os.path.join(src_dir, 'meta.json')) as f:
        src_meta = json.load(f)
    n_tasks = int(src_manifest['n_tasks'])
    base_modes = {k: [int(i) for i in v] for k, v in src_manifest['task_modes'].items()}
    assert set(base_modes) == {'train', 'moderate', 'extreme'}, sorted(base_modes)
    assert sorted(TRAIN_IDS + HELDIN_IDS) == sorted(base_modes['train']), \
        'subset rule must partition the base train split'
    assert not (set(TRAIN_IDS) & set(HELDIN_IDS))
    theta = np.asarray(src_manifest['theta'], dtype=np.float64).reshape(n_tasks, -1)
    # both hull endpoints of the base train split stay in train (1-D families)
    if theta.shape[1] == 1:
        tr = theta[base_modes['train'], 0]
        lo, hi = int(base_modes['train'][int(np.argmin(tr))]), \
            int(base_modes['train'][int(np.argmax(tr))])
        assert lo in TRAIN_IDS and hi in TRAIN_IDS, (lo, hi)
        print('hull endpoints kept in train: id %d (theta %.4f), id %d (theta %.4f)'
              % (lo, theta[lo, 0], hi, theta[hi, 0]))

    task_modes = {
        'train': list(TRAIN_IDS),
        'heldin': list(HELDIN_IDS),
        'moderate': base_modes['moderate'],
        'extreme': base_modes['extreme'],
    }

    # ---- link the task / prompt files (all ids) + the expert-relabel cache --
    counts = {'link': 0, 'copy': 0, 'kept': 0}
    for tid in range(n_tasks):
        for pat in ('task%d.pkl', 'prompt_task%d.pkl'):
            s = os.path.join(src_dir, pat % tid)
            assert os.path.exists(s), s
            counts[link_or_copy(s, os.path.join(dst_dir, pat % tid),
                                link=not args.no_link)] += 1
    n_relabel = 0
    rl_src = os.path.join(src_dir, 'expert_relabel')
    if os.path.isdir(rl_src):
        rl_dst = os.path.join(dst_dir, 'expert_relabel')
        os.makedirs(rl_dst, exist_ok=True)
        for name in sorted(os.listdir(rl_src)):
            counts[link_or_copy(os.path.join(rl_src, name),
                                os.path.join(rl_dst, name),
                                link=not args.no_link)] += 1
            n_relabel += 1
    for name in ('prompt_bank.json', 'conversion.json', 'theta.npy'):
        s = os.path.join(src_dir, name)
        if os.path.exists(s):
            shutil.copyfile(s, os.path.join(dst_dir, name))
    print('[files] %d task/prompt files + %d expert_relabel files: %s'
          % (2 * n_tasks, n_relabel, counts))

    # ---- manifest -----------------------------------------------------------
    manifest = dict(src_manifest)
    manifest.update({
        'family': dst_family,
        'env_name': dst_family,
        'task_modes': task_modes,
        'derived_from': {
            'family': base,
            'dir': src_dir,
            'rule': 'E4 task-count subset: train = 10 of the 20 base train tasks '
                    '(ids %s), the other 10 base train tasks form the NEW split '
                    '"heldin" (ids %s) = held-out in-hull interpolation targets; '
                    'moderate/extreme unchanged; hull and band_boundaries '
                    'unchanged (both hull endpoints kept in train on purpose)'
                    % (TRAIN_IDS, HELDIN_IDS),
            'train_ids': list(TRAIN_IDS),
            'heldin_ids': list(HELDIN_IDS),
            'base_train_ids': base_modes['train'],
            'task_files': 'ids 0-%d hardlinked verbatim from the base family '
                          '(task*.pkl, prompt_task*.pkl, expert_relabel/*), '
                          'byte-identical' % (n_tasks - 1),
            'env_class': 'same as the base family (hullsnap.envs.make_env via '
                         'hullsnap.data_common.base_family)',
        },
        'heldin_protocol': {
            'ids': list(HELDIN_IDS),
            'thetas': [theta[i].tolist() if theta.shape[1] > 1 else float(theta[i, 0])
                       for i in HELDIN_IDS],
            'status': 'inside the training hull, never in train: a genuine '
                      'held-out interpolation test (hull_dist = 0). Not an OOD '
                      'split; eval_rollout.py --splits heldin addresses it.',
        },
        'built_at': time.strftime('%Y-%m-%d %H:%M:%S'),
    })
    with open(os.path.join(dst_dir, 'manifest.json'), 'w') as f:
        json.dump(manifest, f, indent=2)

    # ---- meta (make_meta.py rule: state stats over TRAIN tasks) --------------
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

    targets = src_meta['rtg_target_per_task']
    train_targets = [float(targets[str(i)]) for i in task_modes['train']]
    meta = dict(src_meta)
    meta.update({
        'family': dst_family,
        'task_modes': task_modes,
        'state_mean': state_mean.tolist(),
        'state_std': state_std.tolist(),
        'state_stats_train_tasks': task_modes['train'],
        'state_stats_n_steps': n_steps,
        'state_stats_max_mean_drift_vs_base_in_base_std': drift,
        'base_state_mean': src_meta['state_mean'],
        'base_state_std': src_meta['state_std'],
        'rtg_target_train_mean': float(np.mean(train_targets)),
        'derived_from': base,
    })
    with open(os.path.join(dst_dir, 'meta.json'), 'w') as f:
        json.dump(meta, f, indent=2)
    print('[meta] wrote %s (rtg_scale %s, train target mean %.4f; base %.4f)'
          % (os.path.join(dst_dir, 'meta.json'), meta.get('rtg_scale'),
             meta['rtg_target_train_mean'], src_meta['rtg_target_train_mean']))
    print('[done] %s: train %s, heldin %s, moderate %s, extreme %s'
          % (dst_family, task_modes['train'], task_modes['heldin'],
             task_modes['moderate'], task_modes['extreme']))


if __name__ == '__main__':
    main()

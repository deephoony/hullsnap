import csv
import json
import os
import pickle
import re
import sys

import numpy as np


def install_numpy_core_shim():
    # some trj files were pickled under numpy>=2 (mw-soccer, mw-plate-slide,
    # and the later re-collected moderate bands of mw-reach/mw-push);
    # keep the shim opt-in: it breaks scipy imports if installed globally.
    # The SUBMODULE aliases are required: pickles reference e.g.
    # numpy._core.multiarray, and with only the package alias installed the
    # import machinery re-executes numpy/core/multiarray.py under the alias
    # name -> "SystemError: structseq.c: bad argument to internal function"
    # (and wedges multiprocessing pool workers on the import lock).
    import importlib
    import numpy.core as _numpy_core
    sys.modules.setdefault('numpy._core', _numpy_core)
    for sub in ('multiarray', 'umath', '_multiarray_umath', 'numeric',
                '_internal', '_dtype_ctypes', '_exceptions'):
        try:
            mod = importlib.import_module('numpy.core.' + sub)
        except ImportError:
            continue
        sys.modules.setdefault('numpy._core.' + sub, mod)

# raw per-task SAC data of the offline collection, and the converted datasets (not in this repository)
SRC_ROOT = os.environ.get('HULLSNAP_OFFLINE_DATA', 'offline_data')
OUT_ROOT = os.environ.get('HULLSNAP_DATASETS', 'data')

FAMILY_ALIASES = {
    'cheetah-vel': 'cheetah-vel-custom',
    'ant-goal': 'ant-goal-custom',
    'ant-dir': 'ant-dir-custom',
    'humanoid-dir': 'humanoid-dir-custom',
}

# classical-encoder baseline snapshot windows [lo, hi, stride]
# from the classical baselines' training configurations (train_epoch = eval_epoch)
BASELINE_WINDOWS = {
    'cheetah-vel-custom': [100000, 1000000, 50000],
    'ant-dir-custom': [100000, 1000000, 50000],
    'humanoid-dir-custom': [100000, 1000000, 50000],
    'hopper-mass': [100000, 1000000, 50000],
    'hopper-friction': [100000, 1000000, 50000],
    'walker-mass': [100000, 1000000, 50000],
    'walker-friction': [100000, 1000000, 50000],
    'ant-goal-custom': [1000000, 3000000, 50000],
    'mw-reach': [112500, 175001, 12500],
    'mw-reach-wall': [112500, 162501, 12500],
    'mw-push': [1025000, 1600001, 25000],
    'mw-pick-place': [975000, 1600001, 25000],
    'mw-soccer': [600000, 1025001, 25000],
    'mw-plate-slide': [325000, 950001, 25000],
}

MAX_EP_LEN = 200

TRJ_RE = re.compile(r'^trj_(eval|evalsample)(\d+)_step(\d+)\.npy$')


def resolve_family(name):
    return FAMILY_ALIASES.get(name, name)


# E4 ("does hull-snap depend on the NUMBER of training
# tasks?"): variant families are named <base-alias>-n<K>, e.g. cheetah-vel-n10,
# ant-dir-n10 (10-task subsets of the 20 hull tasks, built by
# scripts/make_subset_dataset.py) and cheetah-vel-n39 (20 real + 19 virtual
# in-hull midpoint tasks, scripts/make_dense_dataset.py). A variant shares the
# base family's env physics, SAC expert bank, raw source data and
# task-parameter geometry; ONLY its converted dataset directory (task set,
# splits, meta statistics) differs. base_family() is the single place that
# maps a variant name back to the canonical base family; every non-variant
# name is returned unchanged, so existing families are unaffected.
_VARIANT_RE = re.compile(r'^(.+)-n(\d+)$')


def base_family(name):
    """'cheetah-vel-n10' -> 'cheetah-vel-custom', 'ant-dir-n10' ->
    'ant-dir-custom', 'cheetah-vel-n39' -> 'cheetah-vel-custom';
    any other name (all existing families) -> itself."""
    m = _VARIANT_RE.match(name)
    if m is None:
        return name
    return resolve_family(m.group(1))


def is_variant_family(name):
    return _VARIANT_RE.match(name) is not None


def task_dir(family, task_id, src_root=SRC_ROOT):
    # raw SAC source data (trajectories, eval CSVs, actors) exists only for the
    # base family; variants (base_family) borrow it
    return os.path.join(src_root, base_family(family), 'goal_idx%d' % task_id)


def list_trj_files(tdir):
    out = []
    for fname in os.listdir(tdir):
        m = TRJ_RE.match(fname)
        if m is None:
            continue
        kind, rollout, step = m.group(1), int(m.group(2)), int(m.group(3))
        out.append((step, kind, rollout, os.path.join(tdir, fname)))
    out.sort()
    return out


def in_window(step, window):
    lo, hi, stride = window
    return lo <= step <= hi and (step - lo) % stride == 0


def load_trj(path):
    raw = np.load(path, allow_pickle=True)
    obs = np.stack(raw[:, 0]).astype(np.float32)
    act = np.stack(raw[:, 1]).astype(np.float32)
    rew = np.array([float(r) for r in raw[:, 2]], dtype=np.float32)
    next_obs = np.stack(raw[:, 3]).astype(np.float32)
    return obs, act, rew, next_obs


def rtg_of(rewards):
    rtg = np.zeros(len(rewards) + 1, dtype=np.float64)
    rtg[:-1] = np.cumsum(rewards[::-1].astype(np.float64))[::-1]
    return rtg.astype(np.float32)


def mode_of(task_id, task_modes):
    for mode, ids in task_modes.items():
        if task_id in ids:
            return mode
    raise ValueError('task %d in no mode' % task_id)


def load_manifest(family_out):
    with open(os.path.join(family_out, 'manifest.json')) as f:
        return json.load(f)


def load_task_pkl(family_out, task_id):
    with open(os.path.join(family_out, 'task%d.pkl' % task_id), 'rb') as f:
        return pickle.load(f)


def dump_pkl_atomic(obj, path):
    tmp = path + '.tmp'
    with open(tmp, 'wb') as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)


def free_gb(path):
    st = os.statvfs(path)
    return st.f_bavail * st.f_frsize / 1e9


def read_eval_csv(family, task_id, src_root=SRC_ROOT):
    path = os.path.join(task_dir(family, task_id, src_root), 'eval%d.csv' % task_id)
    rows = []
    with open(path) as f:
        for row in csv.DictReader(f):
            rows.append((int(float(row['step'])), float(row['episode_reward'])))
    return rows


def read_eval_csv_ext(family, task_id, src_root=SRC_ROOT):
    """Full eval CSV rows as dicts. MuJoCo: step, episode_reward. MW adds
    episode_success + success_rate (kept as None when the column is absent).
    NOTE: some families' logged steps drift off the snapshot grid (hopper
    50011 vs snapshot 50000, mw-reach 50200 vs 50000) -- match by nearest."""
    path = os.path.join(task_dir(family, task_id, src_root), 'eval%d.csv' % task_id)
    rows = []
    with open(path) as f:
        for row in csv.DictReader(f):
            rows.append({
                'step': int(float(row['step'])),
                'episode_reward': float(row['episode_reward']),
                'episode_success': float(row['episode_success'])
                    if 'episode_success' in row else None,
                'success_rate': float(row['success_rate'])
                    if 'success_rate' in row else None,
            })
    return rows

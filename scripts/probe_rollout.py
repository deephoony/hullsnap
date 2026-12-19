# ROLLOUT-STATE residual-stream probe (Task B / D3).
#
# The offline-segment probe (probe_theta.py) is contaminated: layer 0 already
# reads the achieved velocity off the DATA (D2 caveat 1). This probe instead
# consumes hidden states logged DURING rollouts (eval_rollout.py --log_hidden:
# npz key 'hidden' (N, n_layer+1, H) = residual stream at the CURRENT s_t token
# of the main sequence at every env step, where the model must infer theta from
# the prompt + its own generated history).
#
# Protocol:
#   - ridge probes theta_hat = W h + b fitted on TRAIN-split timesteps ONLY;
#     alpha selected per layer by task-level CV on the train tasks.
#   - moderate/extreme timesteps are pure evaluation (never fitted).
#   - layer 0 (post-embed_ln input to block 0) is the mandatory INPUT BASELINE
#     reported next to every deeper layer: on rollout states it reads the
#     achieved behavior of the policy, not a prompt-derived estimate.
#   - headline layer = best train-task-CV layer among layers >= 1 (deeper than
#     the input); the overall argmax is recorded too.
#
# Outputs (to <out_dir>/<family>/):
#   probe_rollout_<run>_<mode>.csv   layer_cv rows (all layers: cv_r2 + per-
#                                    split pooled R^2) + task rows (per-task
#                                    theta_hat mean/std, headline layer AND
#                                    layer-0 baseline)
#   probe_rollout_<run>_<mode>.json  config + selection + split R^2
#   (--t_window LO HI appends _t{LO}-{HI} to both names)
#
# first-step readout: --t_window LO HI restricts EVERY
# stage (ridge fit, task-level CV / layer+alpha selection, split R^2, per-task
# aggregation) to the rows with LO <= t <= HI, e.g. 0 4 = the first five env
# steps, before the agent's own behavior has shaped the states; the steady
# column then averages over the window instead of t >= steady_t. Without the
# flag the script is bit-identical to before.
#
# Run:
#   python scripts/probe_rollout.py \
#       --family cheetah-vel-custom \
#       --rollout .../rollouts_<run>/rollout_few_shot.npz
import sys

import argparse
import csv
import json
import os

import numpy as np

HULLSNAP_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if HULLSNAP_ROOT not in sys.path:
    sys.path.insert(0, HULLSNAP_ROOT)
SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

from probe_theta import ridge_fit, ridge_predict, r2_score  # noqa: E402

from hullsnap.dt_common import (  # noqa: E402
    hull_dist_manifest, load_manifest_splits, thetas_from_manifest,
    train_thetas_from_manifest)

SPLITS = ('train', 'moderate', 'extreme')


def mode_of_file(path):
    stem = os.path.splitext(os.path.basename(path))[0]
    return stem[len('rollout_'):] if stem.startswith('rollout_') else stem


def run_name_of_file(path):
    base = os.path.basename(os.path.dirname(os.path.abspath(path)))
    return base[len('rollouts_'):] if base.startswith('rollouts_') else base


def r2_per_dim(y, yhat):
    """per-output-dimension R^2 list (r2_score is the uniform average)."""
    ssr = ((y - yhat) ** 2).sum(axis=0)
    sst = ((y - y.mean(axis=0)) ** 2).sum(axis=0)
    return [float(v) for v in 1.0 - ssr / np.maximum(sst, 1e-12)]


# D4 MuJoCo families: the LINEAR ridge target must live in the
# family's analysis space, mirroring invert_actions.family_space:
#   walker/hopper-mass: u = log_1.5(theta) (geometric grid; raw-mass targets
#     would let the hull-edge tasks dominate the fit and skew all slopes);
#   ant-dir: (cos theta, sin theta) (a raw circular angle is not a linear
#     target; decoding atan2 of the mean prediction = proper circular mean).
# theta_* / theta_hat_* CSV columns are then in the TRANSFORMED space; the
# resolved transform is recorded in csv rows + json as probe_target.
def resolve_probe_target(family, manifest, theta, requested='auto'):
    hull = manifest.get('hull') or {}
    kind = requested
    if requested == 'auto':
        if hull.get('circular'):
            kind = 'unitvec'
        elif 'log_bounds' in hull:
            kind = 'log_theta'
        else:
            kind = 'theta'
    if kind == 'unitvec':
        ang = theta[:, 0]
        return np.stack([np.cos(ang), np.sin(ang)], axis=1), kind
    if kind == 'log_theta':
        base = float(hull.get('log_base', 1.5))
        return np.log(theta) / np.log(base), kind
    return theta, kind


def cv_alpha_for_layer(X, Y, seg_tid, train_tids, alphas, n_folds):
    """Task-level CV on train tasks for one layer's features.
    Returns (best_alpha, best_cv_r2, {alpha: cv_r2}, per-dim cv_r2 at best)."""
    folds = [[tid for p, tid in enumerate(train_tids) if p % n_folds == f]
             for f in range(n_folds)]
    folds = [f for f in folds if f]
    tr_mask = np.isin(seg_tid, train_tids)
    out = {}
    preds = {}
    for alpha in alphas:
        pred = np.full_like(Y, np.nan)
        for fold in folds:
            hold = np.isin(seg_tid, fold)
            fit = tr_mask & ~hold
            p = ridge_fit(X[fit], Y[fit], alpha)
            pred[hold] = ridge_predict(p, X[hold])
        out[alpha] = r2_score(Y[tr_mask], pred[tr_mask])
        preds[alpha] = pred
    best = max(out, key=out.get)
    cv_dim = r2_per_dim(Y[tr_mask], preds[best][tr_mask])
    return best, out[best], out, cv_dim


def main(args):
    fam_dir = os.path.join(args.data_dir, args.family)
    with open(os.path.join(fam_dir, 'manifest.json')) as f:
        manifest = json.load(f)
    raw_theta = thetas_from_manifest(manifest)
    theta, probe_target = resolve_probe_target(
        args.family, manifest, raw_theta, args.probe_target)
    if probe_target != 'theta':
        print(f'probe target space: {probe_target} (raw theta transformed; '
              'theta_* columns are in this space)')
    d_theta = theta.shape[1]
    splits = load_manifest_splits(manifest)
    train_tids = sorted(splits['train'])
    train_thetas = train_thetas_from_manifest(manifest)
    # E4: manifests may carry extra splits (e.g. 'heldin'
    # for the N10 task-count variants); keep the canonical three first.
    split_names = list(SPLITS) + [s for s in splits if s not in SPLITS]
    splits_of = {tid: s for s in split_names for tid in splits[s]}

    z = np.load(args.rollout, allow_pickle=False)
    if 'hidden' not in z:
        raise KeyError(f'{args.rollout} has no "hidden" key; re-run '
                       'eval_rollout.py with --log_hidden')
    hidden = z['hidden'].astype(np.float64)   # (N, L, H)
    seg_tid = z['task_id']
    tvec = z['t']
    # optional inclusive timestep window (see header); None = all rows
    t_window = None
    if args.t_window is not None:
        lo, hi = int(args.t_window[0]), int(args.t_window[1])
        if lo > hi:
            raise ValueError(f'--t_window LO HI needs LO <= HI, got {lo} {hi}')
        keep = (tvec >= lo) & (tvec <= hi)
        if not keep.any():
            raise ValueError(f'no timesteps with {lo} <= t <= {hi} in '
                             f'{args.rollout}')
        t_window = (lo, hi)
        print(f't_window [{lo}, {hi}]: {int(keep.sum())} of {len(tvec)} '
              'timesteps kept (fit, CV, R^2 and aggregation all restricted)')
        hidden, seg_tid, tvec = hidden[keep], seg_tid[keep], tvec[keep]
    N, n_layers, H = hidden.shape
    mode = mode_of_file(args.rollout)
    run_name = args.run_name or run_name_of_file(args.rollout)
    print(f'{os.path.basename(args.rollout)}: {N} timesteps, {n_layers} layers, '
          f'H={H}, {len(np.unique(seg_tid))} tasks (mode {mode})')

    Y = theta[seg_tid]
    tr_mask = np.isin(seg_tid, train_tids)
    alphas = [float(a) for a in args.alphas.split(',')]

    # splits actually present in this rollout (MW protocol: extreme excluded
    # from all evaluation, so extreme has no timesteps -> no R^2 row for it)
    present = [s for s in split_names if np.isin(seg_tid, splits[s]).any()]

    layer_rows = []
    per_layer = {}
    for L in range(n_layers):
        X = hidden[:, L, :]
        best_alpha, cv_r2, grid, cv_r2_dim = cv_alpha_for_layer(
            X, Y, seg_tid, train_tids, alphas, args.cv_folds)
        probe = ridge_fit(X[tr_mask], Y[tr_mask], best_alpha)
        pred = ridge_predict(probe, X)
        assert np.isfinite(pred).all(), f'non-finite probe predictions, layer {L}'
        split_r2 = {s: r2_score(Y[np.isin(seg_tid, splits[s])],
                                pred[np.isin(seg_tid, splits[s])])
                    for s in present}
        split_r2_dim = {s: r2_per_dim(Y[np.isin(seg_tid, splits[s])],
                                      pred[np.isin(seg_tid, splits[s])])
                        for s in present}
        per_layer[L] = {'alpha': best_alpha, 'cv_r2': cv_r2, 'pred': pred,
                        'split_r2': split_r2, 'alpha_grid': grid,
                        'cv_r2_dim': cv_r2_dim, 'split_r2_dim': split_r2_dim}
        row = {'layer': L, 'alpha': best_alpha, 'cv_r2': cv_r2,
               **{f'r2_{s}': split_r2[s] for s in present}}
        for j in range(d_theta):
            row[f'cv_r2_dim{j}'] = cv_r2_dim[j]
            for s in present:
                row[f'r2_{s}_dim{j}'] = split_r2_dim[s][j]
        layer_rows.append(row)
        print(f'layer {L}: train task-CV R^2 {cv_r2: .4f} (alpha {best_alpha:g}) '
              + ' '.join(f'{s} {split_r2[s]: .4f}' for s in present)
              + ('   <- layer-0 input baseline' if L == 0 else ''))

    sel_any = max(per_layer, key=lambda L: per_layer[L]['cv_r2'])
    deep = [L for L in per_layer if L >= 1]
    sel = max(deep, key=lambda L: per_layer[L]['cv_r2'])
    print(f'headline layer (best cv among layers >= 1): {sel} '
          f'(overall argmax: {sel_any}; layer 0 is the input baseline)')

    task_rows = []
    for role, L in (('headline', sel), ('layer0_baseline', 0)):
        pred = per_layer[L]['pred']
        for tid in sorted(np.unique(seg_tid).tolist()):
            m = seg_tid == tid
            p = pred[m]
            if t_window is None:
                steady = p[tvec[m] >= args.steady_t]
            else:  # window rows only (already restricted above)
                steady = p[(tvec[m] >= t_window[0]) & (tvec[m] <= t_window[1])]
            row = {'row_type': 'task', 'role': role, 'layer': L,
                   'alpha': per_layer[L]['alpha'],
                   'task_id': tid, 'split': splits_of[tid],
                   'n_steps': int(m.sum()),
                   'probe_target': probe_target,
                   'hull_dist': hull_dist_manifest(
                       args.family, raw_theta[tid], manifest, train_thetas)}
            for j in range(d_theta):
                row[f'theta_{j}'] = float(theta[tid, j])
                row[f'theta_hat_mean_{j}'] = float(p[:, j].mean())
                row[f'theta_hat_std_{j}'] = float(p[:, j].std())
                row[f'theta_hat_steady_mean_{j}'] = \
                    float(steady[:, j].mean()) if len(steady) else float('nan')
            task_rows.append(row)

    out_fam = os.path.join(args.out_dir, args.family)
    os.makedirs(out_fam, exist_ok=True)
    suffix = f'_t{t_window[0]}-{t_window[1]}' if t_window is not None else ''
    stem = os.path.join(out_fam, f'probe_rollout_{run_name}_{mode}{suffix}')

    dcols = lambda pfx: [f'{pfx}_{j}' for j in range(d_theta)]  # noqa: E731
    header = (['row_type', 'role', 'layer', 'alpha', 'cv_r2']
              + [f'r2_{s}' for s in present] + ['selected',
               'task_id', 'split', 'n_steps', 'probe_target', 'hull_dist']
              + [f'cv_r2_dim{j}' for j in range(d_theta)]
              + [f'r2_{s}_dim{j}' for s in present for j in range(d_theta)]
              + dcols('theta') + dcols('theta_hat_mean')
              + dcols('theta_hat_std') + dcols('theta_hat_steady_mean'))
    with open(stem + '.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=header, restval='')
        w.writeheader()
        for r in layer_rows:
            w.writerow({'row_type': 'layer_cv', **r,
                        'selected': int(r['layer'] == sel)})
        for r in task_rows:
            w.writerow(r)
    print(f'wrote {stem}.csv')

    with open(stem + '.json', 'w') as f:
        json.dump({
            'family': args.family, 'rollout': os.path.abspath(args.rollout),
            'mode': mode, 'run_name': run_name, 'config': vars(args),
            'n_timesteps': int(N), 'n_layers': int(n_layers), 'hidden_size': int(H),
            't_window': list(t_window) if t_window is not None else None,
            'probe_target': probe_target,
            'headline_layer': int(sel), 'overall_argmax_layer': int(sel_any),
            'per_layer': {str(L): {'alpha': per_layer[L]['alpha'],
                                   'cv_r2': per_layer[L]['cv_r2'],
                                   'split_r2': per_layer[L]['split_r2'],
                                   'cv_r2_dim': per_layer[L]['cv_r2_dim'],
                                   'split_r2_dim': per_layer[L]['split_r2_dim'],
                                   'alpha_grid': per_layer[L]['alpha_grid']}
                          for L in per_layer},
        }, f, indent=2)
    print(f'wrote {stem}.json')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rollout', type=str, required=True,
                        help='one rollout_<mode>.npz with the "hidden" key')
    parser.add_argument('--family', type=str, required=True)
    parser.add_argument('--data_dir', type=str,
                        default=os.environ.get('HULLSNAP_DATASETS', 'data'))
    parser.add_argument('--out_dir', type=str,
                        default=os.environ.get('HULLSNAP_RESULTS', 'results'))
    parser.add_argument('--run_name', type=str, default=None)
    parser.add_argument('--alphas', type=str, default='1e-3,1e-2,1e-1,1,10,100')
    parser.add_argument('--cv_folds', type=int, default=5)
    parser.add_argument('--steady_t', type=int, default=100)
    parser.add_argument('--t_window', type=int, nargs=2, default=None,
                        metavar=('LO', 'HI'),
                        help='inclusive timestep window: fit the probe, run '
                             'the CV / layer selection and aggregate per task '
                             'on rows with LO <= t <= HI only (e.g. 0 4 = '
                             'first five steps); replaces the t >= steady_t '
                             'aggregation and appends _t{LO}-{HI} to the '
                             'output names. Default: all timesteps')
    parser.add_argument('--probe_target', type=str, default='auto',
                        choices=['auto', 'theta', 'log_theta', 'unitvec'],
                        help='ridge target space; auto = manifest-driven '
                             '(circular hull -> unitvec, log hull -> '
                             'log_theta, else raw theta)')
    main(parser.parse_args())

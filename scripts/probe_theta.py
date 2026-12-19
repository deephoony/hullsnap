# Residual-stream linear probe for task-parameter decoding.
#
# Loads a UnifiedDT checkpoint (train_pdt.py format: {'model','iter','args'})
# and a converted family (task{i}.pkl + manifest.json + meta.json + prompt
# bank), forwards OFFLINE segments sampled exactly like training batches
# (hullsnap.dt_common.FamilyData, no gradient), collects the per-layer residual
# stream at the state-token positions of the main sequence
# (UnifiedDT return_hidden_states=True: n_layer+1 tensors (B, K, H);
# index 0 = post-embed_ln input to block 0, index l = stream entering block l,
# index -1 = ln_f output), and fits ridge probes theta_hat = W h + b on TRAIN
# tasks only. Layer, window-position band, and ridge alpha are selected by
# task-level cross-validation on the train split; moderate/extreme tasks are
# pure evaluation (never fitted).
#
# Outputs (to <out_dir>/<family>/):
#   probe_<run_name>.csv            mixed-row CSV, see ROW TYPES below
#   probe_<run_name>.png            saturation plot (theta vs theta_hat for
#                                   1-D families; theta-plane + hull-distance
#                                   error panels otherwise)
#   probe_<run_name>_selection.json full CV grid + selected combo + config
#
# ROW TYPES in the CSV (superset header, blank = not applicable):
#   layer_cv  one row per layer: that layer's best (band, alpha) and its
#             task-level train-CV R^2; selected=1 marks the winning layer.
#   split_r2  pooled segment-level R^2 of the FINAL probe per split
#             (train row is in-sample; moderate/extreme are pure evaluation).
#   task      one row per task: task_id, split, hull_dist, true theta_j,
#             theta_hat_mean_j / theta_hat_std_j across segments (variance
#             columns are mandatory: they separate 'erratic' from 'systematic
#             saturation'), theta_hat_hull_dist, n_segments.
#
# Machinery-test note: on the 5k-iter D0 smoke checkpoint any R^2 is
# acceptable; the pass criterion is end-to-end execution with finite values.
import sys

import argparse
import csv
import itertools
import json
import os
import random
import time

import numpy as np
import torch

HULLSNAP_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if HULLSNAP_ROOT not in sys.path:
    sys.path.insert(0, HULLSNAP_ROOT)

from hullsnap.dt_common import (  # noqa: E402
    hull_dist_manifest, hull_interval_from_manifest, load_dt_checkpoint,
    load_family, thetas_from_manifest, train_thetas_from_manifest)
from hullsnap.task_metric import param_dist  # noqa: E402

# window-position bands: feature = attention-masked mean of the state-token
# hidden state over the last N positions of the K-window (None = all valid
# positions). Left padding puts valid tokens at the window end, so every band
# always contains >= 1 valid position.
BANDS = {'last1': 1, 'last4': 4, 'last8': 8, 'all': None}

# dataviz palette (first three categorical slots; validated all-pairs, light)
SPLIT_COLORS = {'train': '#2a78d6', 'moderate': '#eb6834', 'extreme': '#1baf7a'}
SURFACE, INK, INK2, GRID = '#fcfcfb', '#0b0b0b', '#52514e', '#e6e5e1'
SPLITS = ('train', 'moderate', 'extreme')


def default_run_name(ckpt_path, family):
    parts = os.path.abspath(ckpt_path).split(os.sep)
    stem = os.path.splitext(parts[-1])[0]
    if 'dt_runs' in parts:
        mid = [p for p in parts[parts.index('dt_runs') + 1:-1] if p != family]
        return '_'.join(mid + [stem])
    return f'{parts[-2]}_{stem}'


def collect_features(model, data, task_ids, args, device):
    """Forward offline segments; return ({(layer, band): (N, H) float32},
    tid_of_segment (N,) int). Batching identical to training rows."""
    feats = {}
    seg_tid = []
    n_layers = None
    t0 = time.time()
    for tid in task_ids:
        left = args.segments_per_task
        while left > 0:
            b = min(args.batch_size, left)
            left -= b
            prompt, batch = data.sample_task_segments(
                tid, b, device, stochastic_prompt=(args.prompt_mode == 'stochastic'))
            states, actions, rewards, dones, rtg, timesteps, mask = batch
            with torch.no_grad():
                out = model.forward(
                    states, actions, rewards, rtg[:, :-1], timesteps,
                    attention_mask=mask, prompt=prompt, return_hidden_states=True)
            hidden_states = out[3]
            if n_layers is None:
                n_layers = len(hidden_states)
                for layer, band in itertools.product(range(n_layers), BANDS):
                    feats[(layer, band)] = []
            m_all = mask.to(torch.float32)  # (b, K); 1 = real token
            for band, nlast in BANDS.items():
                m = m_all if nlast is None else \
                    torch.cat([torch.zeros_like(m_all[:, :-nlast]), m_all[:, -nlast:]], dim=1)
                w = m / m.sum(dim=1, keepdim=True)
                for layer, h in enumerate(hidden_states):  # h (b, K, H)
                    feats[(layer, band)].append(
                        (h * w.unsqueeze(-1)).sum(dim=1).cpu().numpy())
            seg_tid.extend([tid] * b)
    feats = {k: np.concatenate(v, axis=0).astype(np.float64) for k, v in feats.items()}
    print(f'collected {len(seg_tid)} segments x {n_layers} layers x {len(BANDS)} bands '
          f'({time.time() - t0:.1f}s)')
    return feats, np.asarray(seg_tid), n_layers


def ridge_fit(X, Y, alpha):
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd = np.where(sd < 1e-8, 1e-8, sd)
    Xs = (X - mu) / sd
    ym = Y.mean(axis=0)
    A = Xs.T @ Xs + alpha * np.eye(X.shape[1])
    W = np.linalg.solve(A, Xs.T @ (Y - ym))
    return {'mu': mu, 'sd': sd, 'ym': ym, 'W': W}


def ridge_predict(p, X):
    return ((X - p['mu']) / p['sd']) @ p['W'] + p['ym']


def r2_score(y, yhat):
    """multi-output R^2, uniform average over theta dims."""
    ssr = ((y - yhat) ** 2).sum(axis=0)
    sst = ((y - y.mean(axis=0)) ** 2).sum(axis=0)
    return float(np.mean(1.0 - ssr / np.maximum(sst, 1e-12)))


def cv_grid(feats, seg_tid, theta, train_tids, layers, alphas, n_folds):
    """task-level CV on train tasks. Returns list of dicts
    {layer, band, alpha, cv_r2} for every combo."""
    folds = [[tid for p, tid in enumerate(train_tids) if p % n_folds == f]
             for f in range(n_folds)]
    folds = [f for f in folds if f]
    tr_mask = np.isin(seg_tid, train_tids)
    Y = theta[seg_tid]
    grid = []
    for layer in layers:
        for band in BANDS:
            X = feats[(layer, band)]
            for alpha in alphas:
                pred = np.full_like(Y, np.nan)
                for fold in folds:
                    hold = np.isin(seg_tid, fold)
                    fit = tr_mask & ~hold
                    p = ridge_fit(X[fit], Y[fit], alpha)
                    pred[hold] = ridge_predict(p, X[hold])
                grid.append({'layer': layer, 'band': band, 'alpha': alpha,
                             'cv_r2': r2_score(Y[tr_mask], pred[tr_mask])})
    return grid


def make_plot(path, family, run_name, manifest, task_rows, seg_pred, seg_tid,
              theta, splits_of, sel, cv_r2, d_theta):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    def style_ax(ax):
        ax.set_facecolor(SURFACE)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
        for s in ('left', 'bottom'):
            ax.spines[s].set_color(GRID)
        ax.tick_params(colors=INK2, labelsize=8)
        ax.grid(True, color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)

    sub = (f'layer {sel["layer"]}, band {sel["band"]}, alpha {sel["alpha"]:g}, '
           f'train task-CV R\u00b2 = {cv_r2:.3f}')
    theta_name = (manifest.get('theta_names') or ['theta'])[0]

    if d_theta == 1:
        fig, ax = plt.subplots(figsize=(7.0, 5.2), dpi=150)
        fig.patch.set_facecolor(SURFACE)
        style_ax(ax)
        lo = min(theta[:, 0].min(), min(r['theta_hat_mean'][0] for r in task_rows))
        hi = max(theta[:, 0].max(), max(r['theta_hat_mean'][0] for r in task_rows))
        pad = 0.05 * (hi - lo)
        lim = (lo - pad, hi + pad)
        ax.plot(lim, lim, ls='--', lw=1.0, color=INK2, zorder=1)
        ax.annotate('identity', xy=(lim[1], lim[1]), xytext=(-4, -12),
                    textcoords='offset points', ha='right', color=INK2, fontsize=8)
        hull = hull_interval_from_manifest(manifest)
        if hull is not None:
            for v in hull:
                ax.axvline(v, ls=':', lw=1.0, color=INK2, zorder=1)
                ax.axhline(v, ls=':', lw=1.0, color=INK2, zorder=1)
            ax.annotate('train hull', xy=(hull[0], lim[1]), xytext=(3, -10),
                        textcoords='offset points', color=INK2, fontsize=8)
        for split in SPLITS:  # faint per-segment cloud
            m = np.asarray([splits_of[t] == split for t in seg_tid])
            ax.scatter(theta[seg_tid[m], 0], seg_pred[m, 0], s=6, lw=0,
                       color=SPLIT_COLORS[split], alpha=0.12, zorder=2)
        for split in SPLITS:  # per-task mean +- std across segments
            rows = [r for r in task_rows if r['split'] == split]
            ax.errorbar([r['theta'][0] for r in rows],
                        [r['theta_hat_mean'][0] for r in rows],
                        yerr=[r['theta_hat_std'][0] for r in rows],
                        fmt='o', ms=5.5, lw=0, elinewidth=1.2, capsize=2.5,
                        color=SPLIT_COLORS[split], ecolor=SPLIT_COLORS[split],
                        markeredgecolor=SURFACE, markeredgewidth=1.0,
                        label=split, zorder=3)
        ax.set_xlabel(f'true theta ({theta_name})', color=INK, fontsize=9)
        ax.set_ylabel('probe theta_hat (mean +- std over segments)', color=INK, fontsize=9)
        ax.legend(frameon=False, fontsize=8, labelcolor=INK, loc='upper left')
    else:
        fig, axes = plt.subplots(1, 2, figsize=(11.0, 5.0), dpi=150)
        fig.patch.set_facecolor(SURFACE)
        axA, axB = axes
        style_ax(axA)
        style_ax(axB)
        hull = manifest.get('hull') or {}
        if hull.get('type') == 'convex_hull_2d':
            v = np.asarray(hull['vertices'], dtype=float)
            v = np.vstack([v, v[:1]])
            axA.plot(v[:, 0], v[:, 1], ls=':', lw=1.0, color=INK2, zorder=1)
        for split in SPLITS:
            rows = [r for r in task_rows if r['split'] == split]
            tt = np.asarray([r['theta'][:2] for r in rows])
            th = np.asarray([r['theta_hat_mean'][:2] for r in rows])
            for a, b in zip(tt, th):
                axA.plot([a[0], b[0]], [a[1], b[1]], lw=0.7,
                         color=SPLIT_COLORS[split], alpha=0.6, zorder=2)
            axA.scatter(tt[:, 0], tt[:, 1], s=22, marker='x', lw=1.2,
                        color=INK2, zorder=3)
            axA.scatter(th[:, 0], th[:, 1], s=30, color=SPLIT_COLORS[split],
                        edgecolor=SURFACE, lw=1.0, label=split, zorder=4)
        names = manifest.get('theta_names') or ['theta_0', 'theta_1']
        axA.set_xlabel(names[0], color=INK, fontsize=9)
        axA.set_ylabel(names[1], color=INK, fontsize=9)
        axA.set_title('true theta (x) -> theta_hat mean (dot)', color=INK, fontsize=9)
        axA.legend(frameon=False, fontsize=8, labelcolor=INK)
        for split in SPLITS:
            rows = [r for r in task_rows if r['split'] == split]
            axB.errorbar([r['hull_dist'] for r in rows],
                         [r['err_mean'] for r in rows],
                         yerr=[r['err_std'] for r in rows],
                         fmt='o', ms=5.5, lw=0, elinewidth=1.2, capsize=2.5,
                         color=SPLIT_COLORS[split], ecolor=SPLIT_COLORS[split],
                         markeredgecolor=SURFACE, markeredgewidth=1.0,
                         label=split, zorder=3)
        axB.set_xlabel('hull distance of true theta', color=INK, fontsize=9)
        axB.set_ylabel('param_dist(theta_hat, theta) (mean +- std)', color=INK, fontsize=9)
        axB.legend(frameon=False, fontsize=8, labelcolor=INK)
    fig.suptitle(f'{family} residual-stream probe \u2014 {run_name}',
                 color=INK, fontsize=11, y=0.98)
    fig.text(0.5, 0.925, sub, ha='center', color=INK2, fontsize=8.5)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def main(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    run_name = args.run_name or default_run_name(args.ckpt, args.family)

    ckpt_probe = torch.load(args.ckpt, map_location='cpu')
    ckpt_args = ckpt_probe['args']
    del ckpt_probe
    if ckpt_args['family'] != args.family:
        raise ValueError(f"ckpt was trained on {ckpt_args['family']}, "
                         f"--family is {args.family}")

    data, manifest = load_family(
        args.data_dir, args.family, K=ckpt_args['K'],
        prompt_length=ckpt_args['prompt_length'],
        rtg_scale=ckpt_args.get('rtg_scale'),
        max_trajs_per_task=args.max_trajs_per_task)
    model, ckpt_args, ckpt_iter = load_dt_checkpoint(
        args.ckpt, data.obs_dim, data.act_dim, data.max_ep_len, device=args.device)
    print(f'loaded {args.ckpt} (iter {ckpt_iter}) on {args.device}')

    splits = data.splits
    train_tids = sorted(splits['train'])
    all_tids = sorted(splits['train'] + splits['moderate'] + splits['extreme'])
    splits_of = {tid: s for s in SPLITS for tid in splits[s]}
    data.load_tasks(all_tids)
    data.load_prompt_bank(all_tids)
    print(f'{args.family}: {len(all_tids)} tasks loaded '
          f'({len(train_tids)} train / {len(splits["moderate"])} moderate / '
          f'{len(splits["extreme"])} extreme)')

    theta = thetas_from_manifest(manifest)
    d_theta = theta.shape[1]
    train_thetas = train_thetas_from_manifest(manifest)

    feats, seg_tid, n_layers = collect_features(model, data, all_tids, args, device)
    layers = list(range(n_layers))
    alphas = [float(a) for a in args.alphas.split(',')]

    # ---- task-level CV on TRAIN tasks: select (layer, band, alpha) ----
    grid = cv_grid(feats, seg_tid, theta, train_tids, layers, alphas, args.cv_folds)
    sel = max(grid, key=lambda g: g['cv_r2'])
    best_per_layer = {L: max((g for g in grid if g['layer'] == L),
                             key=lambda g: g['cv_r2']) for L in layers}
    for L in layers:
        b = best_per_layer[L]
        print(f'layer {L}: best cv_r2 {b["cv_r2"]: .4f} (band {b["band"]}, '
              f'alpha {b["alpha"]:g})' + ('  <- selected' if b is sel else ''))

    # ---- final probe: fit on ALL train segments, evaluate everywhere ----
    X_sel = feats[(sel['layer'], sel['band'])]
    Y = theta[seg_tid]
    tr_mask = np.isin(seg_tid, train_tids)
    probe = ridge_fit(X_sel[tr_mask], Y[tr_mask], sel['alpha'])
    seg_pred = ridge_predict(probe, X_sel)
    assert np.isfinite(seg_pred).all(), 'non-finite probe predictions'

    split_r2 = {}
    for s in SPLITS:
        m = np.isin(seg_tid, splits[s])
        split_r2[s] = r2_score(Y[m], seg_pred[m])
    print('pooled segment R^2: '
          + ', '.join(f'{s} {split_r2[s]:.4f}' for s in SPLITS)
          + '  (train is in-sample; selection metric is the task-CV R^2 '
            f'{sel["cv_r2"]:.4f})')

    task_rows = []
    for tid in all_tids:
        m = seg_tid == tid
        pred = seg_pred[m]
        err = np.array([param_dist(args.family, p, theta[tid]) for p in pred])
        row = {
            'task_id': tid,
            'split': splits_of[tid],
            'n_segments': int(m.sum()),
            'theta': theta[tid],
            'theta_hat_mean': pred.mean(axis=0),
            'theta_hat_std': pred.std(axis=0),
            'hull_dist': hull_dist_manifest(args.family, theta[tid], manifest, train_thetas),
            'theta_hat_hull_dist': hull_dist_manifest(
                args.family, pred.mean(axis=0), manifest, train_thetas),
            'err_mean': float(err.mean()),
            'err_std': float(err.std()),
        }
        task_rows.append(row)

    # ---- outputs ----
    out_fam = os.path.join(args.out_dir, args.family)
    os.makedirs(out_fam, exist_ok=True)
    csv_path = os.path.join(out_fam, f'probe_{run_name}.csv')
    png_path = os.path.join(out_fam, f'probe_{run_name}.png')
    json_path = os.path.join(out_fam, f'probe_{run_name}_selection.json')

    dcols = lambda pfx: [f'{pfx}_{j}' for j in range(d_theta)]  # noqa: E731
    header = (['row_type', 'layer', 'band', 'alpha', 'cv_r2', 'r2', 'selected',
               'split', 'task_id', 'n_segments', 'hull_dist', 'theta_hat_hull_dist',
               'err_mean', 'err_std']
              + dcols('theta') + dcols('theta_hat_mean') + dcols('theta_hat_std'))
    with open(csv_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=header, restval='')
        w.writeheader()
        for L in layers:
            b = best_per_layer[L]
            w.writerow({'row_type': 'layer_cv', 'layer': L, 'band': b['band'],
                        'alpha': b['alpha'], 'cv_r2': b['cv_r2'],
                        'selected': int(b is sel)})
        for s in SPLITS:
            w.writerow({'row_type': 'split_r2', 'layer': sel['layer'],
                        'band': sel['band'], 'alpha': sel['alpha'],
                        'r2': split_r2[s], 'split': s,
                        'n_segments': int(np.isin(seg_tid, splits[s]).sum()),
                        'selected': 1})
        for r in task_rows:
            rec = {'row_type': 'task', 'layer': sel['layer'], 'band': sel['band'],
                   'alpha': sel['alpha'], 'split': r['split'], 'task_id': r['task_id'],
                   'n_segments': r['n_segments'], 'hull_dist': r['hull_dist'],
                   'theta_hat_hull_dist': r['theta_hat_hull_dist'],
                   'err_mean': r['err_mean'], 'err_std': r['err_std']}
            for j in range(d_theta):
                rec[f'theta_{j}'] = r['theta'][j]
                rec[f'theta_hat_mean_{j}'] = r['theta_hat_mean'][j]
                rec[f'theta_hat_std_{j}'] = r['theta_hat_std'][j]
            w.writerow(rec)
    print(f'wrote {csv_path}')

    with open(json_path, 'w') as f:
        json.dump({
            'family': args.family, 'ckpt': os.path.abspath(args.ckpt),
            'ckpt_iter': ckpt_iter, 'run_name': run_name,
            'config': vars(args), 'ckpt_args': ckpt_args,
            'n_layers': n_layers, 'bands': {k: v for k, v in BANDS.items()},
            'selected': sel, 'split_r2': split_r2,
            'best_per_layer': {str(k): v for k, v in best_per_layer.items()},
            'cv_grid': grid,
        }, f, indent=2)
    print(f'wrote {json_path}')

    make_plot(png_path, args.family, run_name, manifest, task_rows, seg_pred,
              seg_tid, theta, splits_of, sel, sel['cv_r2'], d_theta)
    print(f'wrote {png_path}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ckpt', type=str, required=True,
                        help='train_pdt.py checkpoint (model_*.pt)')
    parser.add_argument('--family', type=str, required=True)
    parser.add_argument('--data_dir', type=str,
                        default=os.environ.get('HULLSNAP_DATASETS', 'data'))
    parser.add_argument('--out_dir', type=str,
                        default=os.environ.get('HULLSNAP_RESULTS', 'results'))
    parser.add_argument('--run_name', type=str, default=None,
                        help='output suffix; default derived from ckpt path')
    parser.add_argument('--device', type=str, default='cpu')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--segments_per_task', type=int, default=64)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--max_trajs_per_task', type=int, default=0,
                        help='cap loaded trajectories per task (0 = all)')
    parser.add_argument('--prompt_mode', type=str, default='stochastic',
                        choices=['stochastic', 'best'],
                        help='prompt sampling per segment (training uses stochastic)')
    parser.add_argument('--alphas', type=str, default='1e-3,1e-2,1e-1,1,10,100')
    parser.add_argument('--cv_folds', type=int, default=5)
    main(parser.parse_args())

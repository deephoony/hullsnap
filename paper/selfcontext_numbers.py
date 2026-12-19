#!/usr/bin/env python3
"""Print the numbers of the self-context agents (Appendix G.7), read from t1_summary.json.

    python paper/selfcontext_numbers.py --summary <t1_summary.json> [--out numbers.txt]

Each line gives the quantity, the key of t1_summary.json it is read from, and the value
(mean +- population sd across the six seeds). Prompt-DT, the reference, is the paper's agent with the hull
[1.1, 3.0] m/s (ref_paper_pdt, copied from behavior_summary.json).
"""
import argparse
import json

ARMS = [('ad', 'AD'), ('t2mir_ad', 'AD + MoE'), ('dpt', 'DPT'), ('t2mir_dpt', 'DPT + MoE')]
AD, DPT = ARMS[:2], ARMS[2:]


def pm(v, nd):
    return f'{v[0]:+.{nd}f} +- {v[1]:.{nd}f}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--summary', required=True)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    S = json.load(open(a.summary))
    P = S['_protocol']
    ref = S['ref_paper_pdt']
    L = ['Appendix G.7, self-context agents on HalfCheetah-Vel, %d seeds each (mean +- population sd across seeds)'
         % S['ad']['n_seeds'],
         'Hull of the agents: [%.2f, %.2f] m/s; training speeds %s; task %s (3.0 m/s) left out of every slope and gain'
         % (P['hull'][0], P['hull'][1], P['splits']['train'], P['splits']['edge']), '']

    def row(title, key, nd, arms=ARMS, ref_key=None):
        L.append(f'{title}   [{key}]')
        for arm, name in arms:
            L.append(f'  {name:<10} {pm(S[arm][key], nd)}')
        if ref_key:
            L.append(f'  {"Prompt-DT":<10} {pm(ref[ref_key], nd)}   [ref_paper_pdt {ref_key}]')

    L.append('Results')
    row('In-hull slope, achieved speed', 'behavior:slope_inside', 2, ref_key='behavior:slope_inside')
    row('Training-task return, last five episodes', 'ret_train_last5', 0)
    L.append('  %-10s %.2f   [ref_paper_pdt ret_train]' % ('Prompt-DT', ref['ret_train'][0]))
    row('Fraction of trials standing still (steady speed of the last five episodes below 0.2 m/s), inside the hull',
        'stationary_frac_inside', 2)
    row('Fraction of trials standing still, beyond the hull', 'stationary_frac_beyond', 2)
    row('Pooled gain beyond the hull, both sides and both bands', 'behavior:gain_beyond', 2)
    row('Gain on the near band below the hull (the one positive band of the AD agents)',
        'behavior:gain_moderate_below', 2, AD)
    row('Gain on the near band above the hull', 'behavior:gain_moderate_above', 2, DPT)
    row('Gain on the far band above the hull', 'behavior:gain_extreme_above', 2, DPT)
    row('Gain on the near band below the hull (negative: faster, not slower)', 'behavior:gain_moderate_below', 2, DPT)
    row('Gain on the far band below the hull (negative: faster, not slower)', 'behavior:gain_extreme_below', 2, DPT)
    L.append('First episode, empty context: DPT band means of the achieved speed   [behav_ep0:mean_<band>_<side>]')
    for band in ('extreme', 'moderate'):
        for side in ('below', 'above'):
            v = S['dpt'][f'behav_ep0:mean_{band}_{side}']
            L.append(f'  {band:<8} {side:<5} {v[0]:.2f} +- {v[1]:.2f}')
    L.append('')
    L.append('The post hoc filter: trials with a steady speed of at least 0.2 m/s over the last five episodes')
    row('In-hull slope', 'behav_moving:slope_inside', 2, AD)
    row('Far-band mean below the hull (true %.2f m/s, edge %.1f)'
        % (S['ad']['behav_moving:true_extreme_below'][0], P['hull'][0]), 'behav_moving:mean_extreme_below', 2, AD)
    row('Far-band mean above the hull (true %.2f m/s, edge %.1f)'
        % (S['ad']['behav_moving:true_extreme_above'][0], P['hull'][1]), 'behav_moving:mean_extreme_above', 2, AD)
    row('Gain on the near band below the hull', 'behav_moving:gain_moderate_below', 2, AD)
    text = '\n'.join(L) + '\n'
    if a.out:
        with open(a.out, 'w') as f:
            f.write(text)
    print(text, end='')


if __name__ == '__main__':
    main()

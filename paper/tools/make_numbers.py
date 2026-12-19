#!/usr/bin/env python3
"""Write $HULLSNAP_OUT/results/numbers.tex, one \\n<name> macro per number printed in the main text.

Every value comes from the number ledger (paper/ledger_subset.json in the data), from the per-seed table
paper/n10_lookup_test.csv for the ten-task lookup test, or from positive_control/agg/m4_summary.json for the
positive control of the fixed-state probe. No number is typed here.
Formatting follows the ledger's value-precision convention: two decimals for gains, means, slopes and success
rates, integers for returns and percentages.
"""
import csv
import json
import os
import re
import statistics
import sys
from decimal import Decimal, ROUND_HALF_UP

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mw_gap_seeds  # noqa: E402  (per-seed MetaWorld gaps, shared with make_tables.py)
DATA_ROOT = mw_gap_seeds.DATA_ROOT      # $HULLSNAP_DATA, default data/unpacked of the repository
OUT = os.path.join(os.environ.get('HULLSNAP_OUT', os.getcwd()), 'results', 'numbers.tex')

L = {e['id']: e for e in json.load(open(os.path.join(DATA_ROOT, 'paper', 'ledger_subset.json')))['entries']}


def v(i):
    if i not in L:
        raise SystemExit('missing ledger id: ' + i)
    return L[i]['value']


def f2(x):
    s = '%.2f' % x
    return '$-$' + s[1:] if s.startswith('-') else s


def f0(x):
    s = '%.0f' % x
    return '$-$' + s[1:] if s.startswith('-') else s


def fpct(x):
    return '%.0f' % x


M = {}
# design constants of the readouts (pre-registered cutoffs and gates)
_cut = v('ds__cutoffs__gain')
_m = re.search(r'<= ([0-9.]+) saturation, [0-9.]+-[0-9.]+ partial, >= ([0-9.]+) extrapolation; probe gate CV R\^2 >= '
               r'([0-9.]+) on train tasks; inversion gate train top-1 >= ([0-9.]+); ID eligibility attainment >= ([0-9.]+)', _cut)
M['cutSat'], M['cutExt'], M['gateProbe'], M['gateInv'], M['eligibility'] = _m.groups()
M['adEdge'] = f2(v('ds__ant_dir__hull_sector_centred')[1])

E1 = 'e1__cheetah_vel_custom__e1b_pdt_t04__'
M.update({
    # Q1, fixed-state probe, canonical window
    'hcTrueFarBelow': f2(v(E1 + 'true_extreme_below')), 'hcTrueFarAbove': f2(v(E1 + 'true_extreme_above')),
    'hcPdtFarBelow': f2(v(E1 + 'mean_extreme_below')), 'hcPdtFarAbove': f2(v(E1 + 'mean_extreme_above')),
    'hcPdtGain': f2(v(E1 + 'gain_beyond')),
    'hcPdtSlopeAbove': f2(v(E1 + 'slope_above')), 'hcPdtSlopeBelow': f2(v(E1 + 'slope_below')),
    'pdtGainMax': f2(v('e1__ant_goal_custom__e1b_pdt_t04__gain_beyond')),
    'agPdtQnear': f2(v('e1__ant_goal_custom__e1b_pdt_t04__q_moderate')),
    'agPdtQleft': f2(v('e1__ant_goal_custom__e1b_pdt_t04__q_extreme')),
    'hcDptGain': f2(v('e1__cheetah_vel_custom__e1b_dpt_t04__gain_beyond')),
    'adDptNearAbove': f2(v('e1__ant_dir_custom__e1b_dpt_t04__mean_moderate_above')),
    # controls
    'noPromptLo': f2(v('e1__cheetah_vel_custom__e4_n39_pdt_zs__cv_r2')),
    'noPromptHi': f2(v('e1__cheetah_vel_custom__e3_pdtM_zs__cv_r2')),
    'rtgAgree': f2(max(v('ctrl__rtg_acting__cheetah_vel_custom__slopes__max_abs_diff'),
                       v('ctrl__rtg_acting__cheetah_vel_custom__band_means__max_abs_diff'))),
    # prompt check
    'prBelow': f2(v('sub__audit__prompt_traj_p5__below')), 'prInside': f2(v('sub__audit__prompt_traj_p5__inside')),
    'prAbove': f2(v('sub__audit__prompt_traj_p5__above')),
    # Q2, behavior (per-task return-to-go target)
    'hcPdtAchFarAbove': f2(v('beh__cheetah_vel_custom__paper_pdt__behavior_mean_extreme_above')),
    'hcPdtRetFar': f0(v('sub__ret__cheetah_vel_custom__prompt_dt__ood_extreme')),
    'hcPdtRetId': f0(v('sub__ret__cheetah_vel_custom__prompt_dt__id')),
    'hcExpRetId': f0(v('sub__ret__cheetah_vel_custom__sac_expert__id')),
    'hcExpRetFar': f0(v('sub__ret__cheetah_vel_custom__sac_expert__ood_extreme')),
    'hcDptInvFarAbove': f2(v('sub__t1__cheetah_vel_custom__mini_dpt__bandmean_above')),
    'socIdPdt': f2(v('sub__mwsucc__mw_soccer__prompt_dt__id')),
    'socOodPdt': f2(v('sub__mwsucc__mw_soccer__prompt_dt__ood_moderate')),
})
# The ledger holds the gaps in meters, rounded.  Table 2 prints them in centimeters with one decimal, so the
# range is rounded once from the per-seed values (tools/mw_gap_seeds.py), each checked against its ledger value.
_gap_keys = [k for k in L if k.startswith('sub__mwgap__') and k.endswith('__moderate')]
assert len(_gap_keys) == 12 and all(v(k) < 0 for k in _gap_keys)
_gaps = []
for _k in _gap_keys:
    _fam, _agent = _k[len('sub__mwgap__'):-len('__moderate')].split('__')
    _raw, _ = mw_gap_seeds.mean_sd(_fam.replace('_', '-'), {'prompt_dt': 'pdt', 'mini_dpt': 'dpt'}[_agent], 'moderate')
    assert abs(_raw - v(_k)) <= 0.00051, (_k, _raw, v(_k))
    _gaps.append(abs(_raw))


def _cm1(x):
    return format((Decimal(repr(100 * x))).quantize(Decimal('0.1'), rounding=ROUND_HALF_UP), 'f')


M['gapLo'], M['gapHi'] = _cm1(min(_gaps)), _cm1(max(_gaps))

# Q3, model size and training-task count (constant return-to-go target)
_pdt_beh = [v('beh__cheetah_vel_custom__%s__behavior_gain_beyond' % a)
            for a in ('e2_pdt_crtg', 'e3_pdtM_crtg', 'e3_pdtL_crtg', 'e4_n39_pdt_crtg')] + \
           [v('beh__cheetah_vel_n10__e4_n10_pdt_crtg__behavior_gain_beyond')]
_pdt_ret = [v('beh__cheetah_vel_custom__%s__ret_extreme' % a)
            for a in ('e2_pdt_crtg', 'e3_pdtM_crtg', 'e3_pdtL_crtg', 'e4_n39_pdt_crtg')] + \
           [v('beh__cheetah_vel_n10__e4_n10_pdt_crtg__ret_extreme')]
M.update({
    'behGainHi': f2(max(_pdt_beh)), 'behGainLo': f2(min(_pdt_beh)),
    'retFarHi': f0(max(_pdt_ret)), 'retFarLo': f0(min(_pdt_ret)),
    'pdtSGain': f2(v(E1 + 'gain_beyond')),
    'pdtMGain': f2(v('e1__cheetah_vel_custom__e3_pdtM_tf_t04__gain_beyond')),
    'pdtLGain': f2(v('e1__cheetah_vel_custom__e3_pdtL_tf_t04__gain_beyond')),
    'dptSGain': f2(v('e1__cheetah_vel_custom__e1b_dpt_t04__gain_beyond')),
    'dptMGain': f2(v('e1__cheetah_vel_custom__e3_dptM_tf_t04__gain_beyond')),
    'dptSBeh': f2(v('beh__cheetah_vel_custom__paper_dpt__behavior_gain_beyond')),
    'dptMBeh': f2(v('beh__cheetah_vel_custom__e3_dptM__behavior_gain_beyond')),
    'dptSRet': f0(v('beh__cheetah_vel_custom__paper_dpt__ret_extreme')),
    'dptMRet': f0(v('beh__cheetah_vel_custom__e3_dptM__ret_extreme')),
})

# ten-task lookup test (per-seed rows, mean over seeds)
_rows = list(csv.DictReader(open(os.path.join(DATA_ROOT, 'paper', 'n10_lookup_test.csv'))))


def _n10(arm, readout, col):
    xs = [float(r[col]) for r in _rows if r['family'] == 'cheetah-vel-n10' and r['arm'] == arm and r['readout'] == readout]
    assert len(xs) == 6, (arm, readout, len(xs))
    return statistics.mean(xs)


M['nTenR'] = f2(_n10('pdt', 'TF probe t0-4', 'r_heldin'))
M['nTenFracProbe'] = fpct(100 * _n10('pdt', 'TF probe t0-4', 'frac_closer_train'))
M['nTenFracAch'] = fpct(100 * _n10('pdt', 'achieved (steady)', 'frac_closer_train'))
_dpt_r = [_n10('dpt', ro, 'r_heldin') for ro in ('TF probe t0-4', 'inversion (soft)', 'achieved (steady)')]
M['nTenDptLo'], M['nTenDptHi'] = f2(min(_dpt_r)), f2(max(_dpt_r))

M.update({
    # Q4, classical encoders
    'clsSlopeLo': f2(v('e6__hopper_friction__ertrl__in_slope')),
    'clsSlopeHi': f2(v('e6__cheetah_vel_custom__unicorn__in_slope')),
    'clsGainHi': f2(v('e6__cheetah_vel_custom__unicorn__gain_beyond')),
    'clsGainLo': f2(v('e6__ant_goal_custom__csro__gain_beyond')),
    'clsMFHi': f2(v('e6__hopper_mass__unicorn__gain_beyond')),
    'clsMFLo': f2(v('e6__hopper_friction__csro__gain_beyond')),
    # Section 6, statsC (per-task return-to-go target)
    'scProbeBelow': f2(v('sub__manip__cheetah__rollout_state_probe__statsC__slope_below')),
    'scSpeedBelow': f2(v('sub__manip__cheetah__achieved_speed__statsC__slope_below')),
    'scProbeAbove': f2(v('sub__manip__cheetah__rollout_state_probe__statsC__slope_above')),
    'scSpeedAbove': f2(v('sub__manip__cheetah__achieved_speed__statsC__slope_above')),
    'scRetFar': f0(v('sub__manipret__cheetah_vel_custom__statsc__ood_extreme')),
    'ctlRetFar': f0(v('sub__manipret__cheetah_vel_custom__control_pdt__ood_extreme')),
    'socCtlId': f2(v('sub__manip__mw_soccer__control__success_id')),
    'socScId': f2(v('sub__manip__mw_soccer__statsC__success_id')),
    # Section 7, oracle code and widened range
    'oracleClosed': fpct(v('sub__oracle__decomp__all_below_0_1_1_0__fraction_of_gap_closed_by_oracle')),
    'oracleSpeed': f2(v('sub__oracle__behavior__oracle__above_3_6_4_0__steady_velocity_v')),
    'boundarySpeed': f2(v('sub__oracle__behavior__nearest_hull__above_3_6_4_0__steady_velocity_v')),
    'expRetFarAbove': f0(v('sub__oracle__bands__extreme_above_3_6_4_0__expert')),
    'wideCtl': f2(v('sub__widened__far__achieved_speed__control__value')),
    'wideTr': f2(v('sub__widened__far__achieved_speed__treated_widened__value')),
    'wideRatioLo': f2(v('sub__widened__far__achieved_speed__treated__far_over_hull_slope_ratio')),
    'wideRatioHi': f2(v('sub__widened__far__soft_action_inversion__treated__far_over_hull_slope_ratio')),
})

# Positive control of the fixed-state probe. These values are not in the ledger. They come from
# positive_control/agg/m4_summary.json in the data, written by scripts/aggregate_m4_positive_control.py with the
# aggregation code of the Prompt-DT readouts. The prediction was recorded before the runs.
_m4 = json.load(open(os.path.join(DATA_ROOT, 'positive_control', 'agg', 'm4_summary.json')))
_hc, _ad = _m4['cheetah-vel-custom']['arms'], _m4['ant-dir-custom']['arms']
M.update({
    'pcHcGain': f2(_hc['statsC_tf_t04']['gain_beyond'][0]), 'pcHcFirst': f2(_hc['statsC_act_t0']['gain_beyond'][0]),
    'pcAdNearBelow': f2(_ad['statsC_tf_t04']['gain_moderate_below'][0]),
    'pcAdNearAbove': f2(_ad['statsC_tf_t04']['gain_moderate_above'][0]),
    'pcAdPdtNearBelow': f2(_ad['pdt_tf_t04']['gain_moderate_below'][0]),
    'pcAdPdtNearAbove': f2(_ad['pdt_tf_t04']['gain_moderate_above'][0]),
    'pcAdGain': f2(_ad['statsC_tf_t04']['gain_beyond'][0]), 'pcAdPdtGain': f2(_ad['pdt_tf_t04']['gain_beyond'][0]),
    'pcHcFarBelow': f2(_hc['statsC_tf_t04']['mean_extreme_below'][0]), 'pcHcFarAbove': f2(_hc['statsC_tf_t04']['mean_extreme_above'][0]),
})
for _q in ('mean_extreme_below', 'mean_extreme_above', 'true_extreme_below', 'true_extreme_above'):
    assert abs(_hc['pdt_tf_t04'][_q][0] - v(E1 + _q)) < 5e-4, _q   # \nhcPdtFar*, \nhcTrueFar* are the reference in the text
# the Prompt-DT reference rows are the readouts of the ledger, read again from the same probe files
for _fam, _arms in (('cheetah_vel_custom', _hc), ('ant_dir_custom', _ad)):
    for _q in ('gain_beyond', 'cv_r2', 'slope_inside'):
        assert abs(_arms['pdt_tf_t04'][_q][0] - v('e1__%s__e1b_pdt_t04__%s' % (_fam, _q))) < 5e-4, (_fam, _q)
# guards for the wording of Sections 4 and 5 and of Appendix D
_gate, _sat, _ext = float(M['gateProbe']), float(M['cutSat']), float(M['cutExt'])
for _arm in ('statsC_tf_t04', 'statsC_act_t0'):
    assert _hc[_arm]['n_seeds'] == 6 and _hc[_arm]['cv_r2'][0] >= _gate                       # "passes the gate"
    assert min(_hc[_arm]['per_seed_gain_beyond'].values()) >= _ext                            # "in every seed"
assert _hc['statsC_tf_zs_t04']['cv_r2'][0] < _gate and _ad['statsC_tf_zs_t04']['cv_r2'][0] < _gate   # "fails the gate"
assert _hc['pdt_tf_t04']['gain_beyond'][0] <= _sat
assert _ad['statsC_tf_t04']['cv_r2'][0] >= _gate and _sat < _ad['statsC_tf_t04']['gain_beyond'][0] < _ext   # "part of the target"
assert _ad['statsC_tf_t04']['gain_moderate_above'][0] > _ad['pdt_tf_t04']['gain_moderate_above'][0]
assert _ad['statsC_tf_t04']['gain_moderate_below'][0] > _ad['pdt_tf_t04']['gain_moderate_below'][0]
assert max(_ad['statsC_tf_t04']['gain_moderate_below'][0], _ad['statsC_tf_t04']['gain_moderate_above'][0]) <= _sat  # "stay small"

os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, 'w') as fh:
    fh.write('% generated by tools/make_numbers.py from rev2026-11/ledger.json (and qa/n10_lookup_test.csv, results/m4_summary.json); do not edit\n')
    for k, x in M.items():
        fh.write('\\newcommand{\\n%s}{%s}\n' % (k, x))
print('wrote results/numbers.tex', len(M), 'macros')

#!/usr/bin/env python
"""Write the appendix number macros and the cells of the self-context table.

Every number that the appendix prose prints comes from here, never typed by hand:
  results/app_numbers.tex         \\nap... macros, read from the number ledger (paper/ledger_subset.json in the data)
  table_sources/appselfcontext.tex  the cells of Table tab:appselfcontext, read from the self-context
                                  aggregate (rebuttal/agg/t1_summary.json in the data); tools/make_tables.py
                                  sets the stored copy (paper/tools/table_sources/appselfcontext.tex) in the
                                  common table style and writes results/tab_appselfcontext.tex
Both files go to $HULLSNAP_OUT (default: the current directory). The paper loads the macros in its preamble
with \\input{results/app_numbers}.
Run:  python paper/tools/make_app_numbers.py        or        python reproduce.py numbers
"""
import ast
import json
import math
import os
from decimal import Decimal, ROUND_HALF_UP

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))      # paper/
DATA_ROOT = os.environ.get('HULLSNAP_DATA', os.path.join(os.path.dirname(ROOT), 'data', 'unpacked'))
LEDGER = os.path.join(DATA_ROOT, 'paper', 'ledger_subset.json')
T1 = os.path.join(DATA_ROOT, 'rebuttal', 'agg', 't1_summary.json')
OUT_BASE = os.environ.get('HULLSNAP_OUT', os.getcwd())
OUT_MACROS = os.path.join(OUT_BASE, 'results', 'app_numbers.tex')
OUT_SELFCTX = os.path.join(OUT_BASE, 'table_sources', 'appselfcontext.tex')

entries = {e['id']: e for e in json.load(open(LEDGER))['entries']}


def val(i):
    v = entries[i]['value']
    if isinstance(v, str):
        v = ast.literal_eval(v)
    return v


def num(x, dp, sign=False, thousands=False, ceil=False):
    """Round half up (or up, for a stated maximum) and return a LaTeX-safe string."""
    q = Decimal(1).scaleb(-dp)
    d = Decimal(str(x))
    if ceil:
        d = Decimal(math.ceil(float(d) * 10 ** dp)) / Decimal(10 ** dp)
    d = d.quantize(q, rounding=ROUND_HALF_UP)
    s = f'{abs(d):,.{dp}f}' if thousands else f'{abs(d):.{dp}f}'
    s = s.replace(',', '{,}')
    if d < 0:
        s = '-' + s
    elif sign and d > 0:
        s = '+' + s
    return s


# (macro name, value, decimals, options, ledger ids)  -- the ids are written next to each macro
M = []


def add(name, x, dp, ids, **kw):
    M.append((name, num(x, dp, **kw), ids))


# parameter counts (corr__param_count_sentence: trainable float counts only)
add('napParamCtl', val('param__pdt_s__float'), 0, 'param__pdt_s__float', thousands=True)
add('napExtraStatsC', val('param__statsC_extra_cheetah'), 0, 'param__statsC_extra_cheetah', thousands=True)
add('napExtraFilmB', val('param__filmB_extra_cheetah'), 0, 'param__filmB_extra_cheetah', thousands=True)
# first-step probe input control
add('napLzeroFull', val('e1__cheetah_vel_custom__e1a_pdt_crtg__l0_r2'), 2, 'e1__cheetah_vel_custom__e1a_pdt_crtg__l0_r2')
add('napLzeroTzero', val('e1__cheetah_vel_custom__e1a_pdt_crtg_t0__l0_r2'), 2, 'e1__cheetah_vel_custom__e1a_pdt_crtg_t0__l0_r2')
# out-of-hull reference trajectory
add('napRefNearAbove', val('e1__cheetah_vel_custom__e1b_pdt_ref37__mean_moderate_above'), 2, 'e1__cheetah_vel_custom__e1b_pdt_ref37__mean_moderate_above')
add('napRefFarAbove', val('e1__cheetah_vel_custom__e1b_pdt_ref37__mean_extreme_above'), 2, 'e1__cheetah_vel_custom__e1b_pdt_ref37__mean_extreme_above')
add('napRefGain', val('e1__cheetah_vel_custom__e1b_pdt_ref37__gain_beyond'), 2, 'e1__cheetah_vel_custom__e1b_pdt_ref37__gain_beyond')
add('napRefDptGain', val('e1__cheetah_vel_custom__e1b_dpt_ref37__gain_beyond'), 2, 'e1__cheetah_vel_custom__e1b_dpt_ref37__gain_beyond')
add('napDptGain', val('e1__cheetah_vel_custom__e1b_dpt__gain_beyond'), 2, 'e1__cheetah_vel_custom__e1b_dpt__gain_beyond')
add('napRefAntBelow', val('e1__ant_dir_custom__e1b_pdt_ref37__mean_moderate_below'), 2, 'e1__ant_dir_custom__e1b_pdt_ref37__mean_moderate_below')
add('napRefAntAbove', val('e1__ant_dir_custom__e1b_pdt_ref37__mean_moderate_above'), 2, 'e1__ant_dir_custom__e1b_pdt_ref37__mean_moderate_above')
add('napSectorEdge', val('ds__ant_dir__hull_sector_centred')[1], 2, 'ds__ant_dir__hull_sector_centred')
add('napAntTrue', val('ds__ant_dir__true_band_means')['moderate'], 2, 'ds__ant_dir__true_band_means')
# behavioral readouts
add('napSpeedCorr', val('sub__text__cheetah__speed_readout_expert_corr'), 2, 'sub__text__cheetah__speed_readout_expert_corr')
add('napAntDirErr', val('sub__ant_dir__heading_readout_expert_angle_error_deg'), 1, 'sub__ant_dir__heading_readout_expert_angle_error_deg')
add('napHumErr', val('sub__humanoid__heading_readout_expert_angle_error_deg'), 1, 'sub__humanoid__heading_readout_expert_angle_error_deg')
add('napMWCorrMin', val('sub__mwcorr__expert_readout_train_corr_min__mw_push'), 3, 'sub__mwcorr__expert_readout_train_corr_min__mw_push')
add('napMWCorrMax', val('sub__mwcorr__expert_readout_train_corr_max__mw_pick_place'), 3, 'sub__mwcorr__expert_readout_train_corr_max__mw_pick_place')
# return-to-go target (corr__plan_rtg_delta_claim: slopes and band means within 0.03, per-band gains within 0.11, teacher-forced 0.02)
rtg_sb = max(val('ctrl__rtg_acting__cheetah_vel_custom__slopes__max_abs_diff'), val('ctrl__rtg_acting__cheetah_vel_custom__band_means__max_abs_diff'))
add('napRtgSlope', rtg_sb, 2, 'ctrl__rtg_acting__cheetah_vel_custom__{slopes,band_means}__max_abs_diff')
add('napRtgGain', val('ctrl__rtg_acting__cheetah_vel_custom__per_band_gains__max_abs_diff'), 2, 'ctrl__rtg_acting__cheetah_vel_custom__per_band_gains__max_abs_diff (rounded up)', ceil=True)
rtg_tf = max(val('ctrl__rtg_teacher_forced__cheetah_vel_custom__%s__max_abs_diff' % k) for k in ('slopes', 'band_means', 'per_band_gains', 'gain_beyond'))
add('napRtgTF', rtg_tf, 2, 'ctrl__rtg_teacher_forced__cheetah_vel_custom__*__max_abs_diff')
# slope attribution (corr__F3_probe_slope, corr__slope_attribution_clarification)
add('napLzeroSlope', val('sub__text__cheetah__pdt_layer0_slope_inside'), 3, 'sub__text__cheetah__pdt_layer0_slope_inside')
add('napProbeSlope', val('sub__text__cheetah__pdt_probe_slope_inside'), 3, 'sub__text__cheetah__pdt_probe_slope_inside')
add('napInvSlope', val('sub__t1__cheetah_vel_custom__prompt_dt__slope_inside'), 3, 'sub__t1__cheetah_vel_custom__prompt_dt__slope_inside')
# size and task count
add('napGainL', val('e1__cheetah_vel_custom__e3_pdtL_tf_t04__gain_beyond'), 2, 'e1__cheetah_vel_custom__e3_pdtL_tf_t04__gain_beyond')
add('napGainLsd', entries['e1__cheetah_vel_custom__e3_pdtL_tf_t04__gain_beyond']['sd'], 2, 'e1__cheetah_vel_custom__e3_pdtL_tf_t04__gain_beyond (sd)')
add('napAntMBelow', val('e1__ant_dir_custom__e3_pdtM_tf_t04__mean_moderate_below'), 2, 'e1__ant_dir_custom__e3_pdtM_tf_t04__mean_moderate_below')
add('napAntMAbove', val('e1__ant_dir_custom__e3_pdtM_tf_t04__mean_moderate_above'), 2, 'e1__ant_dir_custom__e3_pdtM_tf_t04__mean_moderate_above')
add('napAntDptMBelow', val('e1__ant_dir_custom__e3_dptM_tf_t04__mean_moderate_below'), 2, 'e1__ant_dir_custom__e3_dptM_tf_t04__mean_moderate_below')
add('napAntDptMAbove', val('e1__ant_dir_custom__e3_dptM_tf_t04__mean_moderate_above'), 2, 'e1__ant_dir_custom__e3_dptM_tf_t04__mean_moderate_above')
add('napAntDptMGainBelow', val('beh__ant_dir_custom__e3_dptM__behavior_gain_moderate_below'), 2, 'beh__ant_dir_custom__e3_dptM__behavior_gain_moderate_below')
add('napAntDptMGainAbove', val('beh__ant_dir_custom__e3_dptM__behavior_gain_moderate_above'), 2, 'beh__ant_dir_custom__e3_dptM__behavior_gain_moderate_above')
add('napPushMSucc', val('mws__mw_push__e3_pdtM_crtg__succ_moderate'), 2, 'mws__mw_push__e3_pdtM_crtg__succ_moderate')
add('napPushSSucc', val('mws__mw_push__e2_pdt_crtg__succ_moderate'), 2, 'mws__mw_push__e2_pdt_crtg__succ_moderate')
# intervention
add('napAntCtlMean', val('sub__manip__ant_dir__probe_bandmean_above_moderate__control'), 2, 'sub__manip__ant_dir__probe_bandmean_above_moderate__control')
add('napAntStatsMean', val('sub__manip__ant_dir__probe_bandmean_above_moderate__statsC'), 2, 'sub__manip__ant_dir__probe_bandmean_above_moderate__statsC')
add('napInvCtl', val('sub__manipgate__cheetah_vel_custom__control__inversion_top1'), 2, 'sub__manipgate__cheetah_vel_custom__control__inversion_top1')
add('napInvStatsC', val('sub__manipgate__cheetah_vel_custom__statsC__inversion_top1'), 2, 'sub__manipgate__cheetah_vel_custom__statsC__inversion_top1')
add('napRetStatsCFar', val('sub__manipret__cheetah_vel_custom__statsc__ood_extreme'), 0, 'sub__manipret__cheetah_vel_custom__statsc__ood_extreme')
add('napRetCtlFar', val('sub__manipret__cheetah_vel_custom__control_pdt__ood_extreme'), 0, 'sub__manipret__cheetah_vel_custom__control_pdt__ood_extreme')
# oracle code
add('napOracleClosed', val('sub__oracle__decomp__all_below_0_1_1_0__fraction_of_gap_closed_by_oracle'), 0, 'sub__oracle__decomp__all_below_0_1_1_0__fraction_of_gap_closed_by_oracle')
add('napOracleFarV', val('sub__oracle__behavior__oracle__above_3_6_4_0__steady_velocity_v'), 2, 'sub__oracle__behavior__oracle__above_3_6_4_0__steady_velocity_v')
add('napBoundFarV', val('sub__oracle__behavior__nearest_hull__above_3_6_4_0__steady_velocity_v'), 2, 'sub__oracle__behavior__nearest_hull__above_3_6_4_0__steady_velocity_v')
add('napExpertFar', val('sub__oracle__bands__extreme_above_3_6_4_0__expert'), 0, 'sub__oracle__bands__extreme_above_3_6_4_0__expert')
# widening
add('napWideNearSpeed', val('sub__widened__near__achieved_speed__treated_widened__value'), 2, 'sub__widened__near__achieved_speed__treated_widened__value')
# Meta-DT
mf = val('sub__metadt__id_attainment__trainer_final_200k__per_seed')
mb = val('sub__metadt__id_attainment__trainer_best_round__per_seed')
M.append(('napMetaFinal', f'{num(min(mf), 2)}$ to ${num(max(mf), 2)}', 'sub__metadt__id_attainment__trainer_final_200k__per_seed'))
M.append(('napMetaBest', f'{num(min(mb), 2)}$ to ${num(max(mb), 2)}', 'sub__metadt__id_attainment__trainer_best_round__per_seed'))
add('napMetaSpeedAbove', val('sub__metadt__achieved_speed_steady__slope_above'), 2, 'sub__metadt__achieved_speed_steady__slope_above')
add('napMetaSpeedIn', val('sub__metadt__achieved_speed_steady__slope_inside'), 2, 'sub__metadt__achieved_speed_steady__slope_inside')
# Theorem 1 constants (t4: surrogate caveat applies to every c)
add('napSpeedCap', val('t4__validation__policy_steady_speed_ceiling_under_oracle_codes'), 2, 't4__validation__policy_steady_speed_ceiling_under_oracle_codes')
c_lo, c_hi = val('t4__headline__c_lower_envelope_range')
add('napCLow', c_lo, 0, 't4__headline__c_lower_envelope_range[0]')
add('napCHigh', c_hi, 0, 't4__headline__c_lower_envelope_range[1]')
add('napDeltaMax', val('t4__headline__delta_out_band_mean_max'), 2, 't4__headline__delta_out_band_mean_max')
add('napRhoMax', val('t4__headline__rho_band_mean_max'), 2, 't4__headline__rho_band_mean_max')
r_lo, r_hi = val('t4__headline__floor_over_measured_range')
add('napFloorRatioLow', r_lo, 2, 't4__headline__floor_over_measured_range[0]')
add('napFloorRatioHigh', r_hi, 2, 't4__headline__floor_over_measured_range[1]')
i_lo, i_hi = val('t4__headline__c_implied_range')
add('napCImpLow', i_lo, 0, 't4__headline__c_implied_range[0]')
add('napCImpHigh', i_hi, 0, 't4__headline__c_implied_range[1]')

os.makedirs(os.path.dirname(OUT_MACROS), exist_ok=True)
with open(OUT_MACROS, 'w') as f:
    f.write('% Generated by tools/make_app_numbers.py from rev2026-11/ledger.json. Do not edit by hand.\n')
    for name, s, ids in M:
        body = '$%s$' % s if '$' in s else '\\ensuremath{%s}' % s
        f.write('\\newcommand{\\%s}{%s}%% ledger: %s\n' % (name, body, ids))

# self-context table
t1 = json.load(open(T1))


def pm(rec, key, dp, sign=True):
    m, s, _ = rec[key]
    return f'${num(m, dp, sign=sign and dp > 0)} \\pm {num(s, dp)}$'


rows = []
for key, label in (('ad', 'AD'), ('t2mir_ad', 'AD, mixture of experts'), ('dpt', 'DPT'), ('t2mir_dpt', 'DPT, mixture of experts')):
    r = t1[key]
    rows.append(f'{label} & {pm(r, "behavior:slope_inside", 2)} & {pm(r, "behavior:gain_beyond", 2)} & '
                f'{pm(r, "ret_train_last5", 0)} & {pm(r, "stationary_frac_inside", 2, sign=False)} & '
                f'{pm(r, "behav_moving:slope_inside", 2)} & {pm(r, "behav_moving:gain_beyond", 2)} \\\\')
ref = t1['ref_paper_pdt']
rows.append(f'Prompt-DT (reference) & {pm(ref, "behavior:slope_inside", 2)} & {pm(ref, "behavior:gain_beyond", 2)} & '
            f'{pm(ref, "ret_train", 0)} & \\hsna & \\hsna & \\hsna \\\\')
hull = t1['_protocol']['hull']
os.makedirs(os.path.dirname(OUT_SELFCTX), exist_ok=True)
with open(OUT_SELFCTX, 'w') as f:
    f.write('% Generated by tools/make_app_numbers.py from t1_summary.json (self-context agents). Do not edit by hand.\n')
    f.write('% Source of tools/make_tables.py, which reads the tabular. The caption of the paper is in app/g_supporting.tex.\n')
    f.write('\\begin{table}[ht]\n')
    f.write('\\caption{\\textbf{Self-context agents on HalfCheetah-Vel.} Achieved speed averaged over the last five of ten episodes, '
            f'read against the agents\' own hull of $[{num(hull[0], 1)}, {num(hull[1], 1)}]$ m/s, and Prompt-DT is read against its own hull. '
            'Standing trials are the fraction of in-hull trials whose steady speed stays below $0.2$ m/s. '
            'The last two columns keep only trials at or above that speed, a filter chosen after the results. Six seeds, mean $\\pm$ sd.}\n')
    f.write('\\label{tab:appselfcontext}\n\\begin{center}\\scriptsize\n\\setlength{\\tabcolsep}{3pt}\n')
    f.write('\\begin{tabular}{lcccccc}\n\\toprule\n')
    f.write(' & \\multicolumn{4}{c}{all trials} & \\multicolumn{2}{c}{moving trials (post hoc)} \\\\\n')
    f.write('\\cmidrule(lr){2-5}\\cmidrule(lr){6-7}\n')
    f.write('Agent & in-hull slope & pooled gain & training return & standing trials & in-hull slope & pooled gain \\\\\n\\midrule\n')
    f.write('\n'.join(rows) + '\n')
    f.write('\\bottomrule\n\\end{tabular}\n\\end{center}\n\\end{table}\n')

print(f'wrote {len(M)} macros to results/app_numbers.tex and the self-context cells to table_sources/appselfcontext.tex')

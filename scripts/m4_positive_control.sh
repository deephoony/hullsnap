#!/bin/bash
# Positive control of the fixed-state probe on statsC (Appendix D.2).
# Same scripts and options as the Prompt-DT fixed-state readouts (teacher-forced replay, and acting
# with a constant return-to-go), applied to the six statsC checkpoints of HalfCheetah-Vel and Ant-Dir.
# CPU only. The prediction and the reading rules were written before the runs.
# Needs the checkpoints ($HULLSNAP_CKPTS/<family>/statsC_seed<k>/model_final.pt), the converted datasets
# ($HULLSNAP_DATASETS), the per-task SAC policies ($HULLSNAP_EXPERT_ROOT) and MuJoCo 2.1 with mujoco-py.
# Outputs go to $HULLSNAP_DATA/positive_control; scripts/aggregate_m4_positive_control.py reads them.
# Markers: TF_INSTRUMENTED / INSTRUMENTED (ok), FAILED_* (failed). Re-running skips finished parts.
cd "$(dirname "$0")/.."
export LD_LIBRARY_PATH=${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}$HOME/.mujoco/mujoco210/bin:/usr/lib/nvidia
export MUJOCO_PY_MUJOCO_PATH=${MUJOCO_PY_MUJOCO_PATH:-$HOME/.mujoco/mujoco210}
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=
PY=${PYTHON:-python}
CK=${HULLSNAP_CKPTS:-checkpoints}
M4=${HULLSNAP_DATA:-results}/positive_control
TF=$M4/analysis_tf; A=$M4/analysis; DD=${HULLSNAP_DATASETS:-data}; LOGS=$M4/logs
mkdir -p $TF $A $LOGS
P=${P:-12}
jobs=$(mktemp)
for fam in ${FAMILIES:-cheetah-vel-custom ant-dir-custom}; do
  tgt=$($PY -c "import json;print(json.load(open('$DD/$fam/meta.json'))['rtg_target_train_mean'])")
  for s in ${SEEDS:-0 1 2 3 4 5}; do
    ck=$CK/$fam/statsC_seed$s/model_final.pt; [ -f $ck ] || { echo "missing $ck"; continue; }
    # (1) teacher-forced replay: few-shot prompt, then the prompt removed (control)
    rn=statsC_seed$s; out=$TF/$fam/rollouts_$rn
    if [ ! -e $out/TF_INSTRUMENTED ]; then
      tf="$PY scripts/teacher_forced_readout.py --arch pdt --ckpt $ck --family $fam --splits train,moderate,extreme --n_prompts 3 --ref_rule best_any --rtg_mode ref --run_name $rn --out_root $TF --torch_threads 4 --data_dir $DD"
      pr="$PY scripts/probe_rollout.py --family $fam --run_name $rn --out_dir $TF --data_dir $DD"
      echo "( rm -f $TF/$fam/FAILED_TF_$rn; $tf && $pr --rollout $out/rollout_few_shot.npz && $pr --rollout $out/rollout_few_shot.npz --t_window 0 4 && $tf --prompt_mode zero_shot && $pr --rollout $out/rollout_zero_shot.npz && $pr --rollout $out/rollout_zero_shot.npz --t_window 0 4 && touch $out/TF_INSTRUMENTED || touch $TF/$fam/FAILED_TF_$rn ) > $LOGS/tf__${fam}__$rn.log 2>&1" >> $jobs
    fi
    # (2) acting with a constant RTG (family train mean): first-step probe
    rn2=statsC_seed${s}_crtg; out2=$A/$fam/rollouts_$rn2
    if [ ! -e $out2/INSTRUMENTED ]; then
      pr2="$PY scripts/probe_rollout.py --rollout $out2/rollout_few_shot.npz --family $fam --run_name $rn2 --out_dir $A --data_dir $DD"
      echo "( rm -f $A/$fam/FAILED_$rn2; $PY scripts/eval_rollout.py --ckpt $ck --family $fam --prompt_mode few_shot --splits train,moderate,extreme --episodes 5 --log_hidden --rtg_target $tgt --device cpu --data_dir $DD --out_root $A --run_name $rn2 && $pr2 && $pr2 --t_window 0 0 && $pr2 --t_window 0 4 && touch $out2/INSTRUMENTED || touch $A/$fam/FAILED_$rn2 ) > $LOGS/act__${fam}__$rn2.log 2>&1" >> $jobs
    fi
  done
done
n=$(wc -l < $jobs)
echo "[m4] $(date '+%F %T') dispatching $n jobs (P=$P)"
xargs -P $P -d '\n' -I CMD bash -c CMD < $jobs
rm -f $jobs
echo "[m4] $(date '+%F %T') done: $(ls $TF/*/rollouts_*/TF_INSTRUMENTED 2>/dev/null | wc -l) teacher-forced, $(ls $A/*/rollouts_*/INSTRUMENTED 2>/dev/null | wc -l) acting, $(ls $TF/*/FAILED_* $A/*/FAILED_* 2>/dev/null | wc -l) failed"

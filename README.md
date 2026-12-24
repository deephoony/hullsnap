# What In-Context Reinforcement Learners Infer About Unseen Tasks

[![arXiv](https://img.shields.io/badge/arXiv-2612.32402-b31b1b.svg)](https://arxiv.org/abs/2612.32402)

Official code of the ICLR 2027 paper

> **What In-Context Reinforcement Learners Infer About Unseen Tasks**  
> Chang-Hoon Jeong, Kisung Shin<sup>\*</sup>, Hanwool Sul<sup>\*</sup>, Luna Sung-eun Jang<sup>\*</sup>, Byoung-Tak Zhang<sup>&dagger;</sup>  
> Seoul National University  
> <sup>\*</sup>Equal contribution. <sup>&dagger;</sup>Corresponding author.  
> *International Conference on Learning Representations (ICLR), 2027*

In-context reinforcement learning agents adapt to a new task from a prompt. The paper studies task families that differ in one continuous parameter, such as a target speed or a body mass, and asks what an agent infers when this parameter lies beyond the range of its training tasks. A wrong inference and a failed execution both lower return, so the paper reads the agent's task estimate while the state is held fixed and only the prompt changes:

1. **Fixed-state readout.** One reference trajectory is replayed under the prompt of every task, and a ridge probe reads the task estimate from the hidden states of the first steps.
2. **Behavioral readouts.** Action inversion against per-task SAC experts and the achieved speed or heading show what the agent then does.
3. **Intervention.** A variant that conditions the policy on an affine function of a prompt statistic moves its estimate beyond the training range, and an oracle task code separates a failure of inference from a failure of execution.

Where the readout is reliable, the estimate of a prompted decision transformer stops at the edge of the training range, although the prompt contains the target.

## What the repository contains

<details>
<summary>The package, the scripts and the shipped files</summary>

| Path | Contents |
| --- | --- |
| `hullsnap/` | The package: models (the prompt-attention and code-bottleneck decision transformer, mini-DPT, a vendored GPT-2), the fourteen task families (`envs/`), data loading, the rollout loop, the expert loader and the task metric |
| `scripts/train_pdt.py`, `scripts/train_dpt.py` | Trainers of Prompt-DT with its variants and of mini-DPT |
| `scripts/eval_rollout.py`, `scripts/eval_rollout_dpt.py` | Rollout loggers (returns, hidden states, MetaWorld success) |
| `scripts/teacher_forced_readout.py` | Teacher-forced replay of one reference trajectory under every prompt (the fixed-state readout) |
| `scripts/probe_rollout.py`, `scripts/probe_theta.py` | Ridge probe on rollout states or on a window of a replay (`--t_window LO HI`) |
| `scripts/invert_actions.py` | Action inversion against the per-task SAC experts |
| `scripts/oracle_z_eval.py` | Rollouts under the measured, oracle and boundary task code |
| `scripts/make_subset_dataset.py`, `scripts/make_dense_dataset.py` | The 10-task and 39-task variants of a dataset |
| `scripts/thm1_constant_sweep.py`, `scripts/thm1_constant_analysis.py` | The constants of Theorem 1, measured |
| `scripts/m4_positive_control.sh`, `scripts/aggregate_m4_positive_control.py` | Positive control of the fixed-state probe (Appendix D.2) |
| `scripts/aggregate_*.py` | Aggregators over seeds and families: probes, behavior and inversion, MetaWorld success, classical context encoders, the negative control, the self-context agents |
| `paper/tools/` | The scripts that write the paper's table bodies (`make_tables.py`), number macros (`make_numbers.py`, `make_app_numbers.py`) and figures (`make_figures.py`), with the stored tables in `table_sources/` |
| `paper/make_tables_rev.py`, `paper/make_figures_rev.py`, `paper/make_figures.py` | The loaders and checks behind those scripts: every value read from a result file is registered, read again and matched against the number ledger |
| `data/results.tar.xz`, `data/MANIFEST.sha256` | The aggregate result files (144 files, 13.7 MB unpacked) and their checksums |
| `expected/` | The outputs of `reproduce.py` on the shipped result files, for `--check` |
| `reproduce.py` | Regenerates the table bodies, the number macros and the figures on a CPU |
| `tests/` | `test_model.py` (model test) and `smoke_readout.py` (the readout pipeline on a small synthetic family) |

</details>

## Regenerating the tables and figures

```sh
python -m pip install -r requirements-reproduce.txt
python reproduce.py all --check
```

The first run unpacks `data/results.tar.xz` into `data/unpacked/` and checks every file against `data/MANIFEST.sha256`. `--check` compares every generated text file byte for byte with the expected file in `expected/`. Outputs go to `out/` (`--out DIR` to change). The run takes about 5 seconds on one CPU core and needs no checkpoint, no dataset and no simulator. One command per group:

<details>
<summary>One command per group, and what each one reads</summary>

```
python reproduce.py numbers      the number macros of the text (results/numbers.tex, results/app_numbers.tex)
python reproduce.py tables       the 44 table bodies of Tables 1 to 43 (results/tab_*.tex)
python reproduce.py table<N>     the body of Table N, for N from 1 to 43
python reproduce.py figures      Figures 1 to 3 (pdf and png) and the values they draw
python reproduce.py figure<N>    the values drawn in Figure N, for N from 1 to 3
python reproduce.py selfcontext  Appendix G.7: aggregation of the self-context agents, and its numbers
python reproduce.py all --check  everything above, compared with the expected files
```

Table, figure and appendix numbers are those of the paper.

- `numbers` runs `paper/tools/make_app_numbers.py` and `paper/tools/make_numbers.py`. They write the 84 macros of the main text and the 59 macros of the appendix, each read from the number ledger (`paper/ledger_subset.json` in the result files, 1056 entries) or from an aggregate file. No number is typed in the scripts.
- `tables` runs `paper/tools/make_tables.py`, which writes one body file per table (`results/tab_<name>.tex`; Table 2 has two). Every value that it takes from a result file goes through `paper/make_tables_rev.py`, which registers the value, reads it again on a fresh load at the end of the run and matches it against the number ledger. The script stops on a mismatch. `tables_verification.log` records the counts (2207 values read again, 1832 matched against the ledger, 0 failures).
- `figures` runs `paper/tools/make_figures.py`, which draws Figures 1 to 3 into `figures/` and checks its inputs and the values it draws through `paper/make_figures_rev.py` (255 checks, 78 of them against the ledger). `results/figlogs/fig_numbers.log` lists the values drawn. `--check` compares this list and not the images, since image bytes depend on the matplotlib version and the fonts. The text inside the figures is set in Liberation Serif when that font is installed.
- `selfcontext` runs `scripts/aggregate_self_context.py` on the shipped per-task outputs of the self-context agents and reproduces `rebuttal/agg/t1_summary.json` and `t1_long.csv` byte for byte.

`paper/make_tables_rev.py` and `paper/make_figures_rev.py` also run on their own, with the same reading and checking. They then write a different table and figure layout, which the paper does not use.

The files in `expected/results/` are the files the paper was compiled from. Their first line names the script that wrote them with the path names of the paper's source tree (`tools/make_tables.py`, `rev2026-11/ledger.json`), and these lines are kept so that the files stay identical.

</details>

### What each table reads

<details>
<summary>The 44 table bodies and the result files behind them</summary>

Ten of the 44 table bodies are not computed from a result file. They are set from a stored table in `paper/tools/table_sources/`, and `make_tables.py` only brings them to the common style. They hold definitions and settings as well as results, and their cells were verified when the stored tables were written. Five more bodies start from a stored table and read or check part of their cells in a result file. The list below marks both kinds as stored and names every result file that is read. Paths in the last column are relative to the unpacked result files.

| Table | Title | Body file | Reads |
| --- | --- | --- | --- |
| 1 | With the state held fixed, the estimate stops at the hull edge | `tab_fixedstate.tex` | `rebuttal/agg/e1_summary.json`, `rebuttal/agg/e5/e1_summary.json` |
| 2 | Behavior stops where the estimate stops | `tab_snapgrid.tex`, `tab_metaworld.tex` | `analysis_grid/_final/snap_grid_dpt.csv`, `analysis_grid/_final/snap_grid_pdt.csv`, `rebuttal/agg/behavior_summary.json`, `rebuttal/agg/e5/grid/snap_grid_dpt.csv`, `rebuttal/agg/e5/grid/snap_grid_pdt.csv`, `rebuttal/agg/mw_success_summary.json`, `{analysis_grid,analysis}/mw-*/d4_*/d4_summary.json` |
| 3 | Size moves the estimate slightly and the behavior not at all | `tab_scale.tex` | `paper/param_counts.json`, `rebuttal/agg/behavior_summary.json`, `rebuttal/agg/e1_summary.json` |
| 4 | With statsC, estimate and behavior follow the target on one side | `tab_swap.tex` | `analysis_grid/_final/manipulation.csv` |
| 5 | The fourteen task families | `tab_appfamilies.tex` | stored: `appfamilies.tex` |
| 6 | Training hull and held-out bands of the MuJoCo families | `tab_appsplits.tex` | stored: `appsplits.tex` |
| 7 | Held-out bands of the MetaWorld families | `tab_appsplitsmw.tex` | stored: `appsplits.tex` |
| 8 | Hyperparameters | `tab_apphyper.tex` | stored: `apphyper.tex` |
| 9 | Trainable parameter counts of every variant | `tab_appparams.tex` | stored: `appparams.tex` |
| 10 | Positive control | `tab_apppositive.tex` | `positive_control/agg/m4_summary.json` |
| 11 | Pooled canonical-window gain of each seed in the positive control | `tab_apppositiveseeds.tex` | `positive_control/agg/m4_summary.json` |
| 12 | Readout quality on training tasks | `tab_appattain.tex` | stored: `appattain.tex` |
| 13 | Which fixed-state window passes the probe gate, for every family and agent | `tab_appgates.tex` | `rebuttal/agg/e1_summary.json`, `rebuttal/agg/e5/e1_summary.json` |
| 14 | Corrected model-free screen of the hand-designed statistics | `tab_appprecheck.tex` | stored: `appprecheck.tex` |
| 15 | Band means of the fixed-state probe behind Table 1 | `tab_appfixedstate.tex` | `rebuttal/agg/e1_summary.json`, `rebuttal/agg/e5/e1_summary.json` |
| 16 | Input control of the fixed-state probe | `tab_appinputcontrol.tex` | `rebuttal/agg/e1_summary.json`, `rebuttal/agg/e5/e1_summary.json` |
| 17 | MetaWorld displacement behind Table 1 | `tab_appfixedmw.tex` | `rebuttal/agg/e1_summary.json`, `rebuttal/agg/e5/e1_summary.json` |
| 18 | Band means of the behavioral readouts behind Table 2 | `tab_appbehavior.tex` | `analysis_grid/_final/snap_grid_dpt.csv`, `analysis_grid/_final/snap_grid_pdt.csv`, `rebuttal/agg/behavior_summary.json`, `rebuttal/agg/e5/grid/snap_grid_dpt.csv`, `rebuttal/agg/e5/grid/snap_grid_pdt.csv` |
| 19 | Slopes of the behavioral readouts on HalfCheetah-Vel | `tab_appbehslopes.tex` | `analysis_grid/_final/snap_grid_dpt.csv`, `analysis_grid/_final/snap_grid_pdt.csv`, `rebuttal/agg/behavior_summary.json`, `rebuttal/agg/e5/grid/snap_grid_dpt.csv`, `rebuttal/agg/e5/grid/snap_grid_pdt.csv` |
| 20 | Band-mean return on the MuJoCo families | `tab_appreturns.tex` | stored: `appreturns.tex`; `analysis_grid/_final/snap_grid_dpt.csv`, `analysis_grid/_final/snap_grid_pdt.csv`, `rebuttal/agg/e5/grid/snap_grid_dpt.csv`, `rebuttal/agg/e5/grid/snap_grid_pdt.csv` |
| 21 | Band-mean return on the MetaWorld families | `tab_appreturnsmw.tex` | stored: `appreturns.tex`; `analysis_grid/_final/snap_grid_dpt.csv`, `analysis_grid/_final/snap_grid_pdt.csv`, `rebuttal/agg/e5/grid/snap_grid_dpt.csv`, `rebuttal/agg/e5/grid/snap_grid_pdt.csv` |
| 22 | Where no probe passes, behavior stops short of the expert | `tab_appmetaworld.tex` | `analysis_grid/_final/snap_grid_dpt.csv`, `analysis_grid/_final/snap_grid_pdt.csv`, `rebuttal/agg/e1_summary.json`, `{analysis_grid,analysis}/mw-*/d4_*/d4_summary.json` |
| 23 | Band means of every readout in the size and task-count sweep | `tab_appsweep.tex` | `rebuttal/agg/behavior_summary.json`, `rebuttal/agg/e1_long.csv`, `rebuttal/agg/e1_summary.json` |
| 24 | Canonical-window pooled gain of each seed | `tab_appsweepseeds.tex` | `rebuttal/agg/behavior_summary.json`, `rebuttal/agg/e1_long.csv`, `rebuttal/agg/e1_summary.json` |
| 25 | Held-in probe readouts of the ten-task variants | `tab_appn10.tex` | `rebuttal/agg/behavior_summary.json`, `rebuttal/agg/e1_summary.json` |
| 26 | Held-in behavior and return of the ten-task variants | `tab_appn10beh.tex` | `rebuttal/agg/behavior_summary.json`, `rebuttal/agg/e1_summary.json` |
| 27 | Held-in estimates of the ten-task variants lie near a training task | `tab_appn10lookup.tex` | `paper/n10_lookup_test.csv` |
| 28 | The return-to-go target does not change the acting readouts | `tab_apprtg.tex` | `rebuttal/agg/behavior_summary.json`, `rebuttal/agg/e1_summary.json` |
| 29 | The teacher-forced probe under two return-to-go targets | `tab_apprtgtf.tex` | `rebuttal/agg/behavior_summary.json`, `rebuttal/agg/e1_summary.json` |
| 30 | Removing the prompt leaves the return token as the only source of task information | `tab_appnoprompt.tex` | `rebuttal/agg/behavior_summary.json`, `rebuttal/agg/e1_summary.json` |
| 31 | Classical context encoders keep their task code inside the hull on all eight families | `tab_appclassical8.tex` | `rebuttal/agg/e5/e6_summary.json`, `rebuttal/agg/e6_summary.json` |
| 32 | The intervention on MetaWorld, family by family | `tab_appmwswap.tex` | stored: `appmwswap.tex`; `analysis_grid/_final/manipulation.csv` |
| 33 | Band-mean return on HalfCheetah-Vel under the measured, oracle and boundary codes | `tab_apporacle.tex` | stored: `apporacle.tex`, `appdecomp.tex` |
| 34 | Decomposition of the return gap on HalfCheetah-Vel | `tab_appdecomp.tex` | stored: `apporacle.tex`, `appdecomp.tex` |
| 35 | Steady-state behavior on HalfCheetah-Vel | `tab_appbehav.tex` | stored: `appbehav.tex`; `analysis/cheetah-vel-custom/oracle_z_final/oracle_z_behavior.csv` |
| 36 | The far band after widening | `tab_appwidefar.tex` | stored: `appwidefar.tex`; `analysis/cheetah-vel-widened/d5_bands.csv`, `analysis/cheetah-vel-widened/d5_summary.json` |
| 37 | Prompt check of the context on HalfCheetah-Vel | `tab_appaudit.tex` | stored: `appaudit.tex` |
| 38 | On the excluded families, the statistic of statsC does not identify the task parameter, as predicted | `tab_appnegctrl.tex` | `rebuttal/agg/t3_long.csv`, `rebuttal/agg/t3_summary.json` |
| 39 | Gains beyond the hull in the negative control | `tab_appnegctrlgain.tex` | `rebuttal/agg/t3_long.csv`, `rebuttal/agg/t3_summary.json` |
| 40 | The return sharpness c of Theorem 1, measured on HalfCheetah-Vel | `tab_appthm1.tex` | `rebuttal/analysis/cheetah-vel-custom/thm1_sweep/thm1_constants.json` |
| 41 | The slack of the estimate of Prompt-DT beyond the hull | `tab_appthm1slack.tex` | `rebuttal/analysis/cheetah-vel-custom/thm1_sweep/thm1_constants.json` |
| 42 | The bound of Theorem 1 against the measured return loss of Prompt-DT | `tab_appthm1bound.tex` | `rebuttal/analysis/cheetah-vel-custom/thm1_sweep/thm1_constants.json` |
| 43 | Self-context agents on HalfCheetah-Vel | `tab_appselfcontext.tex` | `rebuttal/agg/t1_summary.json` |

</details>

## The result files

<details>
<summary>The layout, and what was edited</summary>

`data/results.tar.xz` unpacks to the layout the scripts read (`$HULLSNAP_DATA`):

```
rebuttal/agg/                 aggregates of the fixed-state and constant return-to-go readouts: e1 (probes),
                              behavior (achieved speed, heading, inversion), e6 (classical encoders),
                              mw_success, t3 (negative control), t1 (self-context agents);
                              *_summary.json with the per-seed rows in *_long.csv
rebuttal/agg/e5/              the same aggregates with the corrected Ant-Goal band (task 30 removed): e1, e6,
                              the grid, the intervention table, classical encoders, context check
analysis_grid/_final/         the merged grid of the acting readouts and the intervention table
analysis_grid/<family>/, analysis/<family>/
                              d4_summary.json: the per-seed gap to the expert on the MetaWorld families
positive_control/agg/         m4_summary.json and m4_long.csv: the positive control of the fixed-state
                              probe (Tables 10 and 11)
rebuttal/analysis/cheetah-vel-custom/thm1_sweep/   thm1_constants.json, thm1_c_long.csv, thm1_slack_long.csv
rebuttal/analysis/cheetah-vel-custom/self_context/ per-task outputs of the self-context agents
rebuttal/analysis/, rebuttal/analysis_tf/, analysis/   the per-seed HalfCheetah-Vel Prompt-DT readout files that
                              Figures 2 and 3 draw, and the oracle, widened-range and prompt-check files
paper/                        param_counts.json (Table 9), n10_lookup_test.csv (Table 27),
                              ledger_subset.json
```

The directory name `rebuttal/` is the name under which the scripts read these files. It holds the readouts that were added after the first version of the paper.

Every value is as the aggregators wrote it. In 6 files a free-text note field was shortened (references to working notes removed), and no numeric field was changed: `analysis_grid/_final/snap_grid_dpt.csv`, `analysis_grid/_final/snap_grid_pdt.csv`, `rebuttal/agg/e5/grid/snap_grid_dpt.csv`, `rebuttal/agg/e5/grid/snap_grid_pdt.csv`, `rebuttal/agg/e5/manip/manipulation.csv`, `rebuttal/agg/mw_success_summary.json`.

The self-context agents of Appendix G.7 (AD, DPT and their mixture-of-experts variants) were trained and rolled out with a separate code base. Their rollouts are shipped as per-task outputs (`per_task.csv`: returns and achieved speeds per window, averaged over trials; `steady_velocity.csv`: the achieved steady speed of every task, trial and episode), and `scripts/aggregate_self_context.py` is the aggregation step.

</details>

## Running a readout on a checkpoint

<details>
<summary>The commands, family by family</summary>

The readouts need checkpoints, the converted datasets and the per-task SAC policies, which are not uploaded yet (see Checkpoints and datasets below). With them, the readouts of the paper are run as follows (HalfCheetah-Vel, Prompt-DT, seed 0). MuJoCo 2.1 with mujoco-py is needed for the rollouts and for the sanity rollout of the inversion. The teacher-forced replay and the probes run on a CPU without a simulator.

```sh
python -m pip install -r requirements.txt          # and a MuJoCo 2.1 / mujoco-py install
export HULLSNAP_DATASETS=/path/to/datasets         # <family>/manifest.json, meta.json, task<i>.pkl, prompt_task<i>.pkl
export HULLSNAP_DATA=/path/to/results              # the readout outputs; the aggregators read them here
export HULLSNAP_EXPERT_ROOT=/path/to/sac_policies  # <family>/goal_idx<i>/actor_step<S>.pkl (inversion, mini-DPT labels)
CKPT=/path/to/checkpoints/cheetah-vel-custom/pdt_seed0/model_final.pt
A=$HULLSNAP_DATA/rebuttal/analysis
TF=$HULLSNAP_DATA/rebuttal/analysis_tf

# acting rollouts with hidden states, constant return-to-go (the family's training-mean expert return)
RTG=$(python -c "import json; print(json.load(open('$HULLSNAP_DATASETS/cheetah-vel-custom/meta.json'))['rtg_target_train_mean'])")
python scripts/eval_rollout.py --ckpt $CKPT --family cheetah-vel-custom --out_root $A --run_name pdt_seed0_crtg \
    --prompt_mode few_shot --episodes 5 --log_hidden --rtg_target $RTG --device cpu
R=$A/cheetah-vel-custom/rollouts_pdt_seed0_crtg/rollout_few_shot.npz
python scripts/probe_rollout.py --rollout $R --family cheetah-vel-custom --out_dir $A                 # rollout-state probe
python scripts/probe_rollout.py --rollout $R --family cheetah-vel-custom --out_dir $A --t_window 0 0  # first-step probe
python scripts/invert_actions.py --rollouts $R --family cheetah-vel-custom --out_root $A              # inversion, achieved speed

# the fixed-state readout: the expert trajectory of the 2.0 m/s training task replayed under every
# task's prompt, with the reference task's return-to-go; then the probe in the canonical window
python scripts/teacher_forced_readout.py --arch pdt --ckpt $CKPT --family cheetah-vel-custom --out_root $TF \
    --n_prompts 3 --ref_rule best_any --rtg_mode ref
python scripts/probe_rollout.py --rollout $TF/cheetah-vel-custom/rollouts_pdt_seed0_iter100000/rollout_few_shot.npz \
    --family cheetah-vel-custom --out_dir $TF --t_window 0 4

# mini-DPT: train, roll out with hidden states, replay; the probes are the same calls
python scripts/train_dpt.py --family cheetah-vel-custom --out_dir /path/to/checkpoints --seed 0
DCKPT=/path/to/checkpoints/cheetah-vel-custom/dpt_seed0/model_final.pt
python scripts/eval_rollout_dpt.py --ckpt $DCKPT --family cheetah-vel-custom --out_root $A --episodes 5 --log_hidden
python scripts/teacher_forced_readout.py --arch dpt --ckpt $DCKPT --family cheetah-vel-custom --out_root $TF \
    --n_prompts 3 --ref_rule best_any

# aggregation over seeds and families (each script lists its arms and file patterns)
python scripts/aggregate_probes.py --out $HULLSNAP_DATA/rebuttal/agg
python scripts/aggregate_behavior.py --out $HULLSNAP_DATA/rebuttal/agg

# positive control of the fixed-state probe on the statsC checkpoints (Appendix D.2)
HULLSNAP_CKPTS=/path/to/checkpoints bash scripts/m4_positive_control.sh
python scripts/aggregate_m4_positive_control.py
```

Without `--rtg_target`, the rollouts use each task's own expert return, the protocol of the acting readouts in Tables 2 and 4. The other variants train with `scripts/train_pdt.py`: `--mode context_z --context_encoder stats` is statsC and `--context_encoder gru` is filmB, `--prompt_mode iid` is the prompt of i.i.d. transitions, and `--n_layer`, `--embed_dim` and `--n_head` set the larger variants (Appendix C). `--help` on any script lists its options.

Without checkpoints, `python tests/smoke_readout.py` runs this pipeline on a small synthetic family. It trains a one-layer Prompt-DT and a one-layer mini-DPT for 40 iterations, runs the teacher-forced replay for both and the probe on each replay (about 20 seconds on a CPU; it needs torch and numpy only). `python -m unittest discover -s tests` runs the model test.

</details>

## Checkpoints and datasets

The checkpoints, the converted offline datasets, the per-task SAC experts and the logged rollouts with hidden states are too large for a git repository, and they are not uploaded yet. They will be hosted separately, and this section will then link to them. The rollout code of the self-context agents belongs to a separate code base, and this section will link to it as well once it is released. Until then the readouts and the aggregators over them cannot be rerun, while the table and figure scripts and the self-context aggregation can, since they read only the result files shipped here.

## What is not included

- The conversion pipeline from raw expert rollouts to per-task trajectory files and the prompt-bank builder, the trainers and evaluators of the classical context encoders and of Meta-DT, and the builder of the widened-range dataset.
- The per-family aggregators of the acting readouts and the merge step that assembled the grid and the intervention table. Their merged outputs are included.
- The training code of the self-context agents (Appendix G.7), which belongs to a separate code base. Their per-task outputs and the aggregation step are included.
- The computation of `n10_lookup_test.csv` (Table 27) from the per-task readout files of the ten-task variants, and the per-seed sweep grid behind `thm1_constants.json` (Tables 40 to 42). The two result files are included.

## Requirements

Tested with Python 3.10.20, torch 2.11.0, numpy 1.23.5, scipy 1.15.3, pandas 2.3.3, matplotlib 3.10.8, gym 0.23.1 and mujoco-py 2.1.2.14 (MetaWorld 3.0.0 with mujoco 3.6.0). `requirements.txt` lists the packages of the trainers and readouts, `requirements-metaworld.txt` adds the MetaWorld families, and `requirements-reproduce.txt` is enough for `reproduce.py` (the `selfcontext` target also needs torch, CPU only).

## Environment variables

<details>
<summary>The six variables and their defaults</summary>

```
HULLSNAP_DATASETS     converted datasets (default ./data)
HULLSNAP_RESULTS      default output root of the trainers and rollout loggers (default ./results)
HULLSNAP_DATA         result files read by the aggregators and the paper scripts
                      (aggregators: default ./results; paper scripts: default data/unpacked)
HULLSNAP_EXPERT_ROOT  per-task SAC policies (also HULLSNAP_OFFLINE_DATA; default ./offline_data)
HULLSNAP_CKPTS        checkpoints read by scripts/m4_positive_control.sh and, for the training
                      attainment, by scripts/aggregate_negative_control.py (default ./checkpoints)
HULLSNAP_OUT          output directory of the paper scripts (default: the current directory)
```

</details>

## Citation

```bibtex
@inproceedings{jeong2027what,
  title     = {What In-Context Reinforcement Learners Infer About Unseen Tasks},
  author    = {Jeong, Chang-Hoon and Shin, Kisung and Sul, Hanwool and Jang, Luna Sung-eun and Zhang, Byoung-Tak},
  booktitle = {International Conference on Learning Representations},
  year      = {2027},
  url       = {https://arxiv.org/abs/2612.32402}
}
```

## License and third-party notices

MIT (see [LICENSE](LICENSE)). The vendored model code follows the Decision Transformer and Prompt-DT releases (MIT license) and the GPT-2 implementation of HuggingFace transformers (Apache 2.0), whose headers it keeps. `hullsnap/envs/assets/ant.xml` is the ant model of rlkit (MIT license).

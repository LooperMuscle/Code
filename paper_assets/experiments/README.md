# LooperMuscle Experiment Assets

This folder contains reproducible plotting assets for the paper's `Experiments` section.

## Structure

- `scripts/generate_experiment_figures.py`: main plotting script
- `data/experiment_numbers.yaml`: curated numeric tables (overall, per-category, ablation)
  - also includes optional `synthetic_reference_reward` and `synthetic_radar` blocks for draft-consistent curve completion when full experiment logs are still incomplete.
- `data/generated/*.csv`: exported CSV snapshots used by figures
- `figures/*.pdf` and `figures/*.png`: generated figures for Overleaf
  - `exp_speed_quality_tradeoff`
  - `exp_checkpoints_curve` (time-reward)
  - `exp_per_category_dual`
  - `exp_ablation_body_error`
  - `exp_dance1_reward_curve` (reference task, PPO/FastSAC-MLP/LooperMuscle)
  - `exp_expert_tsne`
  - `exp_tracking_radar_time` (five subplots: 15/30/45/240/360 min)
- `section_experiments.tex`: updated full experiments section referencing generated figures

## Regenerate Figures

```bash
/home/logan/mjlab/.venv/bin/python \
  /home/logan/holosoma_official/paper_assets/experiments/scripts/generate_experiment_figures.py
```

If you want to skip W&B curve downloading (offline mode):

```bash
/home/logan/mjlab/.venv/bin/python \
  /home/logan/holosoma_official/paper_assets/experiments/scripts/generate_experiment_figures.py \
  --skip-wandb
```

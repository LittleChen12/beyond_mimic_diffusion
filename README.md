# beyond_mimic_diffusion

BeyondMimic-style reproduction pipeline (paper: `2508.08241v4.pdf`):

```text
motion tracking policy rollouts
  -> DAgger-distilled conditional action VAE
  -> state-latent trajectories
  -> transformer diffusion denoiser
  -> test-time guidance (joystick / waypoint / obstacle / inpainting)
```

This is a cleaned reproduction repository, not the official BeyondMimic
codebase.

## Install

```bash
git clone git@github.com:LittleChen12/beyond_mimic_diffusion.git
cd beyond_mimic_diffusion
pip install -e ".[analysis,dev]"          # CPU smoke pipeline + tests
pip install -r requirements/torch.txt     # VAE / denoiser training
```

## Quick Smoke Pipeline (no dataset, no simulator, CPU-only)

```bash
python scripts/00_setup/check_environment.py
python scripts/01_data/make_synthetic_fixture.py
python scripts/03_teacher_rollout/collect_teacher_rollout.py \
  --input data/processed/synthetic_lafan1_g1.npz \
  --output data/teacher_rollouts/teacher_rollout_train.npz
python scripts/02_tracking/eval_tracking_policy.py \
  --rollout data/teacher_rollouts/teacher_rollout_train.npz
python scripts/05_state_latent/build_state_latent_dataset.py \
  --rollout data/teacher_rollouts/teacher_rollout_train.npz \
  --output data/state_latent/train_windows.npz
python scripts/07_guidance/eval_guidance.py \
  --dataset data/state_latent/train_windows.npz
python scripts/08_visualization/summarize_outputs.py
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest
```

## Layout

```text
scripts/   command-line entrypoints by pipeline stage (00 setup ... 08 visualization)
src/       importable implementation (beyondmimic_repro)
tests/     dependency-light regression tests
data/, checkpoints/, outputs/   local artifacts, ignored by git
```

Stage numbering: `00` setup, `01` motion data, `02` tracking-rollout schema
eval, `03` teacher rollout collection, `04` conditional action VAE, `05`
state-latent dataset, `06` transformer diffusion denoiser, `07` test-time
guidance, `08` output summaries.

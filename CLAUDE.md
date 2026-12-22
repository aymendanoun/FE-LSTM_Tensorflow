# FE-LSTM: context for coding agents (Claude Code, Gemini CLI)

`GEMINI.md` is a symlink to this file: edit CLAUDE.md only.

## What this project is
Reproduction and modernisation of FE-LSTM, from Aymen Danoun's Ph.D. (I2M Bordeaux, 2019-2022).
LSTM networks learn the history-dependent (nonlinear, path-dependent) constitutive response of
heterogeneous / architected materials from micro-scale simulations. The trained network is then used
as the constitutive law inside the Fedoo finite element code, which made multiscale simulations
up to 99% faster. The repository is public and linked from Aymen's portfolio.

## Three self-contained stages
Each folder has its own `src/<package>/`, `scripts/`, `configs/`, `tests/`, `reference_results/`,
`pyproject.toml` and README. Stages exchange files only (no imports between stages).
1. `database_generation/` (package `database_generation`): periodic RVE (microgen) and strain-driven
   micro-simulations (fedoo + simcoon) -> `path_*.csv`.
2. `training/` (package `lstm_training`): trains the stress LSTM (Keras 3) -> `.npz` weights +
   `architecture.json`.
3. `fe_lstm/` (package `fe_lstm`): the LSTM as a fedoo constitutive law (NumPy inference).

All three are implemented and have been run end to end. Read the README of the stage you are
changing. Past results, failed runs and the reasons behind decisions are in `docs/PROJECT_NOTES.md`:
read the relevant section before changing the loading, loss, tangent or state update.

## Decisions (Aymen's; change only when explicitly asked)
- `state_update: consistent` for all FE runs, configs, scripts and new code. `legacy` is only for
  reproducing the thesis code, and fails on the specimen.
- `tangent: finite_difference`, and train the stress network only. The converged FE solution depends
  only on the stress network, and this tangent always agrees with it.
- Unweighted loss (`time_weights: null`). Increment weighting only via
  `training_gyroid_3d_weighted.yaml`.
- The first-increment error of the stress network is accepted: no elastic term, no `floor` tuning.
- Networks meant for FE runs are trained on all six strain components, +/- (`sampling: mixed`).
- `legacy/` was removed. The original PhD scripts are at the git tag `thesis-code`
  (`git show thesis-code:legacy/<path>`): read them there, never restore them. `legacy/...` paths in
  docstrings refer to that tag.

## Rules
- Keep the scientific behaviour identical to the thesis (same architecture, scaling, loading paths)
  unless asked otherwise, and note every deliberate change in the stage's README.
- Each stage gets regression tests in `<stage>/tests/` comparing against
  `<stage>/reference_results/` with an explicit numerical tolerance.
- Hyperparameters and paths belong in `<stage>/configs/*.yaml`, not hard-coded. Paths in configs are
  relative to the stage folder.
- Do not commit large data or trained models (see `.gitignore`); small reference files only.
- Start from an up-to-date `main`, with a new branch per task.
- Add dated results and decisions to `docs/PROJECT_NOTES.md`. Edit this file only when a rule, a
  decision or an open step changes.

## Checking your work
- Run the tests of the stage you changed, once. Run the full suite once at the end (about 90 s;
  86 passed, 6 skipped on 2026-12-22). For docs or comments, run no tests.
- Don't benchmark, compare old and new, or re-run passing tests unless asked.
- Check as much as needed when a change can alter the numbers: constitutive law, Newton criterion,
  loading, scaling, weight export, or fedoo / simcoon versions.
- Ask before launching a full database generation (about 9 h) or a full training run (about 20 min).
- Do what was asked. List other work worth doing at the end and leave it alone.

## Traps
- fedoo 1.1.0 and simcoon 2.5.1 are pinned: the regression references depend on them. Don't upgrade.
- microgen, gmsh and mmg live only in the `felstm-geometry` env; installing microgen in `felstm`
  would downgrade numpy / pyvista / VTK.
- Supported Dense activations must stay in sync in `training/src/lstm_training/model.py`,
  `export.py` and `fe_lstm/src/fe_lstm/model/numpy_lstm.py`.
- Test file and helper module names must be unique across stages; never `from conftest import`.
- Only on Aymen's Mac, not in git, slow or impossible to regenerate, so never delete or overwrite:
  `database_generation/data/`, `training/models/`, `fe_lstm/results/`, `fe_lstm/models/thesis/`.

## Commands
macOS, Apple Silicon; TensorFlow runs on the CPU.
```bash
conda activate felstm
pip install -e database_generation -e training -e fe_lstm
pytest                                   # from the repo root: all three stages
pytest fe_lstm/tests                     # one stage
cd fe_lstm && python scripts/run_fe.py   # stage scripts run from their stage folder
```

## Open steps
1. Compare the force-displacement curve and stress fields with the thesis figures.
2. Analytic Jacobian of the LSTM step, to replace finite differences.
3. Accuracy of the stress network late in reversals.

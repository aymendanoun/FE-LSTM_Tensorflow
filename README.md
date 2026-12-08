# FE-LSTM (TensorFlow)

[![tests](https://github.com/aymendanoun/FE-LSTM_Tensorflow/actions/workflows/tests.yml/badge.svg)](https://github.com/aymendanoun/FE-LSTM_Tensorflow/actions/workflows/tests.yml)

**LSTM networks as data-driven constitutive laws for multiscale finite element simulations of
architected materials.**

FE-LSTM comes from my Ph.D. in Mechanical Engineering at I2M Bordeaux (2019-2022). Instead of
solving a micro-scale finite element problem at every integration point of a structure (FE²), a
recurrent neural network trained on micro-simulations predicts the history-dependent
(elastoplastic, path-dependent) homogenized response of the material. Embedded in the finite element
solver Fedoo, it made multiscale simulations **up to 99% faster**, so HPC-scale computations could
run on a standard desktop. The thesis received the **CSMA PhD Thesis Award 2022**.

Thesis: [theses.fr/2022BORD0293](https://theses.fr/2022BORD0293)

This repository rebuilds the whole workflow on the current scientific Python stack (TensorFlow /
Keras 3, fedoo 1.x, simcoon 2.x, microgen), with configs, tests and documentation for every stage.
The original PhD scripts are kept at the git tag [`thesis-code`](https://github.com/aymendanoun/FE-LSTM_Tensorflow/tree/thesis-code/legacy); the `legacy/...` paths mentioned in
docstrings and stage READMEs refer to them.

![FE-LSTM: von Mises stress in a specimen with holes, computed with the LSTM constitutive law](docs/figures/fe_von_mises.png)

## Workflow

Three self-contained stages, one folder each, which exchange files only:

| Stage | Folder | Does | Produces |
|-------|--------|------|----------|
| 1 | [`database_generation/`](database_generation/) | Builds a periodic RVE (microgen + mmg) and runs strain-driven micro-simulations along random 6D loading paths (fedoo + simcoon, periodic BC, elastoplasticity) | strain, stress and tangent histories |
| 2 | [`training/`](training/) | Trains the LSTM on these histories (Keras 3) and exports its weights | `.npz` weights + `architecture.json` |
| 3 | [`fe_lstm/`](fe_lstm/) | Uses the LSTM as the constitutive law of a fedoo FE simulation (NumPy inference at every Gauss point) | FE fields, force-displacement curves |

Each stage has its own package, scripts, YAML configs, tests and README.

## Results

**Micro-structures.** Stage 1 ships nine periodic, FE-ready RVE meshes (octet truss of the thesis,
gyroid, Neovius, Schwarz P/D, spherical pores, honeycomb...), built with microgen and remeshed with
mmg while keeping periodicity.

![RVE examples](database_generation/rve_examples/preview.png)

**Training.** Database of 1000 micro-simulations on a gyroid RVE, each 100 increments of a random
6D strain path (proportional, reversed and random loadings, Sobol sampling). The stress LSTM
(2 LSTM layers of 50 units + Dense 50) reaches a test NMSE of 1.0% (R² 0.976-0.992 per component)
on paths it never saw, including unloading and reversal:

![Stress LSTM on a test path and training curves](docs/figures/training_stress_lstm.png)

**Structural simulation.** The trained network is the constitutive law of a 3D tensile test on a
specimen with holes (3260 tetrahedra). The tangent stiffness is the finite-difference derivative of
the stress network, so Newton-Raphson converges in about 2 iterations per increment; 100 increments
take about 2 minutes on a laptop CPU.

<img src="docs/figures/fe_force_displacement.png" alt="Force-displacement curves" width="480">

## Installation

```bash
conda env create -f environment.yml
conda activate felstm
pip install -e database_generation -e training -e fe_lstm
pytest                      # tests of the three stages
```

Building your own RVE with microgen needs a small extra `felstm-geometry` environment: see
[`database_generation/README.md`](database_generation/README.md). The ready-made meshes of
[`database_generation/rve_examples/`](database_generation/rve_examples/README.md) do not.

## Usage

Each stage runs from its own folder; every setting is in its `configs/*.yaml`.

```bash
cd database_generation && python scripts/generate_database.py --config configs/database_gyroid_3d.yaml
cd training            && python scripts/train.py --config configs/training_gyroid_3d.yaml
cd fe_lstm             && python scripts/run_fe.py --weights ../training/models/gyroid_3d/weights_scaler_3D
```

On a 10-core laptop: about 9 h for the 1000-path gyroid database (parallel, resumable), 20 min of
training, 2 min for the FE simulation. The figures above are made by
[`docs/figures/make_figures.py`](docs/figures/make_figures.py).

## Status and limitations

- [x] Stage 3 ported to fedoo 1.x; runs with the original thesis networks
- [x] Stage 1 rebuilt on microgen + fedoo 1.x; thesis RVE reproduced (stiffness within 0.7%)
- [x] Stage 2 ported to Keras 3, every hyperparameter configurable
- [x] Full workflow run end to end on a gyroid RVE (results above)
- [ ] Quantitative comparison with the thesis results and with full FE² simulations
- [ ] Analytic Jacobian of the LSTM step to replace finite differences

Known limitations:
- The databases and trained networks are not in the repository (size); they are regenerated by
  stages 1 and 2. The original thesis networks are not distributed.
- The network is less accurate on the very first increment of a path (tiny stresses), which shows
  as a softer start of the force-displacement curve, and on late reversals.
- The micro-scale RVE meshes are not mesh-converged (same mesh size as the thesis).

Deliberate changes from the thesis are listed in each stage's README.

## License

The code of this repository is under the MIT license, see [LICENSE](LICENSE). It relies on
[fedoo](https://github.com/3MAH/fedoo), [simcoon](https://github.com/3MAH/simcoon) and
[microgen](https://github.com/3MAH/microgen), which are GPL-3.0 and installed separately (see
[NOTICE](NOTICE)).

## Acknowledgements

Modernisation of the original code done with the help of AI coding assistants (Claude Code).
The micro-structures use microgen, fedoo and simcoon from the 3MAH group.

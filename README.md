# Generalization Guarantees for Representation Learning via Data-Dependent Gaussian Mixture Priors

This repository provides a modular and efficient implementation of the methods introduced in:

> **Generalization Guarantees for Representation Learning via Data-Dependent Gaussian Mixture Priors**

---

## Overview

This codebase implements a regularization framework for stochastic encoder networks (variational representation learning). The core idea is to replace the standard fixed Gaussian prior used in VIB with a **data-dependent Gaussian Mixture prior** whose centers are updated online during training. This yields tighter generalization bounds and improved empirical performance.

Three regularization modes are supported:

| `reg_type` | Description |
|---|---|
| `no_reg` | No regularization (standard cross-entropy training) |
| `vib` | Variational Information Bottleneck with a standard Gaussian prior |
| `gm` | GM prior — data-dependent Gaussian Mixture prior (this paper) |

---

## Requirements

```
torch
torchvision
hydra-core
omegaconf
numpy
matplotlib
```

Install with:

```bash
pip install torch torchvision hydra-core omegaconf numpy matplotlib
```

---

## Datasets

Supported datasets: **MNIST**, **CIFAR-10**, **CIFAR-100**.

Datasets are loaded from the directory specified by `dataset.dset_dir` in `config/config.yaml` (default: `datasets/`). They are expected to already be downloaded; set `download=True` in `src/datasets.py` for automatic download on first run.

Expected directory layout:

```
datasets/
  MNIST/
  CIFAR10/
  CIFAR100/
```

---

## Usage

Training is configured via `config/config.yaml` and launched with:

```bash
python main.py
```

[Hydra](https://hydra.cc) is used for configuration management. Any config value can be overridden from the command line:

```bash
# Change regularizer and beta
python main.py reg.reg_type=gm reg.beta_list=[1.0,2.5,5.0]

# Change dataset and model
python main.py dataset.dataset=CIFAR100 model.model_name=Resnet

# Run on CPU
python main.py run.device=cpu
```

Results are saved to `saved/results/` when `save_params.save_results=True`.

---

## Configuration

All options live in `config/config.yaml`. Key parameters:

### `run`
| Parameter | Description |
|---|---|
| `device` | `"cuda"` or `"cpu"` |
| `num_repetitions` | Number of independent repetitions |
| `seed_list` | List of seeds, one used per repetition |
| `track_stats` | Whether to record accuracy at intermediate epochs |

### `reg`
| Parameter | Description |
|---|---|
| `reg_type` | `'no_reg'`, `'vib'`, or `'gm'` |
| `beta_list` | Regularization strength(s) to sweep |
| `num_centers_list` | Number of GM components per class |
| `mov_coeff_mean` | Smoothing coefficient for updating center means |
| `mov_coeff_var` | Smoothing coefficient for updating center variances |
| `dist_scale_mean` | Distortion scale applied to the mean term in the lossy KL |
| `dist_offset_var` | Variance offset applied in the lossy KL term |
| `noise_level` | Std of noise injected into center means each iteration |
| `sample_weight_method` | `'uniform'` or `'alpha'` (weight samples by mixture weights) |
| `perturbation_flag` | Enable center reinitialization when centers collapse or stagnate |

### `opt`
| Parameter | Description |
|---|---|
| `epoch` | Number of training epochs |
| `lr_list` | Learning rate(s) to sweep |
| `batch_size` | Batch size |
| `gamma` | Exponential LR decay rate per epoch |
| `second_optimization` | Enable a second gradient step per iteration using center samples |

### `model`
| Parameter | Description |
|---|---|
| `model_name` | `'CNN4'` (4-layer CNN) or `'Resnet'` (ResNet-18) |
| `dim_lv` | Latent variable dimension |
| `num_avg` | Number of latent samples averaged at inference |
| `model_mode` | `'stochastic'` (reparameterization) or `'deterministic'` |

---

## Project Structure

```
├── main.py                        # Entry point: sweep loop and result saving
├── config/
│   └── config.yaml                # All hyperparameters
├── src/
│   ├── solver.py                  # Training loop, evaluation, statistics
│   ├── model.py                   # Encoder–decoder architecture (CNN4 / ResNet)
│   ├── datasets.py                # Dataset loading (MNIST, CIFAR-10, CIFAR-100)
│   └── defs.py                    # Config utilities, sweep helpers, printing
├── regularizers/
│   ├── regularizer.py             # Base regularizer class
│   ├── regularizer_registry.py    # Factory and hyperparameter registry
│   ├── vib_regularizer.py         # VIB (standard Gaussian prior)
│   ├── gm_regularizer.py          # GM prior (this paper)
│   └── functions.py               # KL divergence and helper functions
└── analysis/
    └── analysis_utils.py          # Utilities for aggregating and plotting results
```

---

## Sweeping Hyperparameters

Any config parameter can be turned into a sweep by appending `_list` to its name. The main loop automatically iterates over all combinations:

```yaml
reg:
  beta_list: [1.0, 2.5, 5.0]
  num_centers_list: [3, 5, 10]
```

This runs 9 configurations (3 × 3). Results for each combination are saved separately and can be aggregated with the utilities in `analysis/analysis_utils.py`.

Parameters listed under `exception_list_variables` are list-valued but not swept (e.g. `seed_list`).

---

## Analysis

`analysis/analysis_utils.py` provides functions for loading, aggregating, and plotting results across multiple saved runs. See `plots.ipynb` for example usage.

---

## Citation

If you use this code, please cite:

```bibtex
@inproceedings{sefidgaran2025generalization,
  title     = {Generalization Guarantees for Representation Learning via Data-Dependent Gaussian Mixture Priors},
  author    = {Milad Sefidgaran and Abdellatif Zaidi and Piotr Krasnowski},
  booktitle = {The Thirteenth International Conference on Learning Representations},
  year      = {2025},
  url       = {https://openreview.net/forum?id=fGdF8Bq1FV}
}
```

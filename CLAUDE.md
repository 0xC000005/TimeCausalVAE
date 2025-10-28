# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Time-Causal VAE is a PyTorch-based research implementation for generating robust financial time series. The project implements various VAE architectures (VAE, CVAE, BetaVAE, InfoVAE, InfoCVAE) with temporal components for modeling financial data like Black-Scholes, Heston, and S&P500/VIX time series.

## Environment Setup

**Python Version**: 3.11
**PyTorch Version**: 2.5

**Installation**:
```bash
python -m pip install -r requirements/development.txt
```

**Regenerating requirements** (if modifying `requirements/development.in`):
```bash
python -m piptools compile requirements/train.in --output-file requirements/train.txt
python -m pip install -r requirements/development.txt
```

## Core Architecture

### Project Structure

- `src/tsvae/`: Core VAE implementation
  - `models/`: Model architectures (VAE, InfoVAE, CVAE, encoders, decoders, priors)
  - `dataset/`: Data pipeline and financial dataset implementations
  - `trainers/`: Training logic, callbacks, and pipeline orchestration
  - `utils/`: Utilities for logging, random seeds, etc.
- `src/experiments/`: Experiment utilities and pipelines
- `src/evaluations/`: Evaluation metrics including optimal stopping, log utility, signature MMD, adapted Wasserstein distance
- `configs/`: YAML configuration files for different datasets and models
- `notebooks/`: Jupyter notebooks for training examples and evaluation
- `trained_models/`: Saved model weights and configurations

### Model Architecture Pipeline

The codebase follows a modular pipeline architecture:

1. **DataPipeline** (`tsvae/dataset/data_pipeline.py`): Loads datasets based on config
2. **NetworkPipeline** (`tsvae/models/network_pipeline.py`): Constructs models from configs by assembling:
   - Encoder (LSTM-based or MLP)
   - Decoder (LSTM-based, MLP, or NeuralSDE)
   - Prior (Gaussian or RealNVP flow)
   - Conditioner (for conditional models)
3. **TrainingPipeline** (`tsvae/trainers/training_pipeline.py`): Orchestrates training with callbacks
4. **ExperimentPipeline** (`src/experiments/experiment_utils.py`): End-to-end experiment runner

### Key Model Classes

All models inherit from `BaseModel` (`tsvae/models/base.py`) which defines:
- `forward()`: Training forward pass returning `ModelOutput` with loss components
- `generation()`: Sample generation from prior
- `save()` / `load_from_folder()`: Model serialization

Model hierarchy:
- `VAE` → `InfoVAE` (adds MMD loss)
- `CVAE` (conditional) → `InfoCVAE` (conditional + MMD)
- `BetaVAE` (beta-weighted KLD)

### Configuration System

Experiments are configured via YAML files in `configs/<dataset>/`. Example structure:
```yaml
model: InfoCVAE
encoder: CLSTMRes
decoder: CLSTMRes
prior: RealNVP
dataset: BSprice

# Dimensions
data_dim: 1
latent_dim: 2
data_length: 60

# Training
optimizer: Adam
lr: 0.001
epochs: 500
train_batch_size: 256

# Model-specific hyperparameters
beta: 0.04
alpha: 0.04

# Data transforms
transform: log
inv_transform: exp
```

Configs specify:
- Model architecture components (encoder/decoder/prior types)
- Dataset and dimensions
- Hyperparameters (learning rate, batch size, epochs)
- Component-specific parameters (E_* for encoder, D_* for decoder, P_* for prior)

### Data Transforms

Models support data transformations (log/exp) applied before encoding and inverted after decoding. This is crucial for financial data where log-returns are standard.

## Common Workflows

### Training a Model

**Interactive (Jupyter)**: See `notebooks/example.ipynb` for the canonical training example.

**Programmatic**:
```python
from experiments.experiment_utils import ExperimentPipeline
import yaml

with open('configs/BSprice/infocvae.yaml') as f:
    exp_config = yaml.safe_load(f)

exp_pipeline = ExperimentPipeline(
    exp_config=exp_config,
    base_output_dir='./output',
    new_config={'epochs': 100, 'wandb': False}
)
exp_pipeline.train()
```

### Model Evaluation

Evaluation notebooks demonstrate:
- `notebooks/BlackScholes.ipynb`: Black-Scholes evaluation
- `notebooks/Heston.ipynb`: Heston model evaluation
- `notebooks/PDV.ipynb`: Path-dependent volatility
- `notebooks/SP500.ipynb`: S&P500 and VIX data
- `notebooks/2Dtoydistributions.ipynb`: 2D toy examples

Evaluation includes metrics from external libraries (see References in README).

### WandB Integration

To use Weights & Biases logging:
1. Set `wandb: true` in config or `new_config`
2. Update `entity_name` in `tsvae/trainers/training_pipeline.py:51` to your wandb entity
3. Logs are saved to `<base_output_dir>/wandb/`

### Output Directory Structure

Experiments save to:
```
<base_output_dir>/results/<dataset>_timestep_<n>/model_<model>_De_<decoder>_En_<encoder>_Prior_<prior>_Con_<conditioner>_Dis_<discriminator>_comment_<comment>/
```

Contains:
- `exp_config.yaml`: Full experiment configuration
- Model checkpoints at `steps_saving` intervals
- `final_model/`: Final trained model
- Prediction visualizations at `steps_predict` intervals

## Important Implementation Details

### Model Forward Pass
The `forward()` method must return a `ModelOutput` dictionary containing at minimum:
- `loss`: Total loss for backpropagation
- `recon_loss`: Reconstruction loss component
- `reg_loss`: Regularization/KLD loss component

### Encoder/Decoder Interface
- Encoders output `embedding` (mean) and `log_covariance`
- Decoders take latent `z` (and condition `c` for CVAE) and return `reconstruction`
- LSTM variants support residual connections (`CLSTMRes`)

### Prior Models
- `GaussianPrior`: Standard normal prior
- `RealNVP`: Normalizing flow prior for more flexible distributions

### Trainer Callbacks
Training supports callbacks (e.g., `WandbCallback` in `tsvae/trainers/training_callbacks.py`) that hook into training events (on_epoch_end, on_train_begin, etc.).

## Dataset Information

Available datasets in `src/tsvae/dataset/`:
- `blackscholes.py`: Black-Scholes simulated prices
- `stochasticvol.py`: Heston stochastic volatility
- `pdv.py`: Path-dependent volatility
- `stock.py`: Real S&P500/VIX data
- `toy2d.py`: 2D synthetic distributions
- `anm.py`: Additive noise models

Datasets are loaded via `DataPipeline` which instantiates the appropriate class based on the `dataset` field in config.

### Loading Datasets with ModelEvaluator (Important!)

When using `ModelEvaluator` to load trained models, **you must call `load_data()` before accessing `base_dataset`**:

```python
from evaluations.hyperparameter import ModelEvaluator

# Load model
model_evaluator = ModelEvaluator(model_dir, base_data_dir="./data")

# IMPORTANT: Call load_data() first to initialize base_dataset
test_data, gen_data, recon_data = model_evaluator.load_data(n_sample_test=2400, seed=99)

# Now base_dataset is available with .path, .vix, etc.
ds = model_evaluator.data_ppl.base_dataset
print(ds.path)  # ✓ Works
print(ds.vix)   # ✓ Works (for SP500VIX dataset)
```

**Why this matters**: The `DataPipeline` only initializes `base_dataset` when it's called (which happens inside `load_data()`). Accessing it before calling `load_data()` returns `None` and causes `AttributeError`.

## Code Style Notes

- The codebase uses dataclasses for configs (inheriting from `BaseConfig`)
- Logging via `get_console_logger` from `tsvae.utils.logger_utils`
- Random seeds set via `set_seed()` from `tsvae.utils.random_utils`
- Follows a pipeline pattern: data → model → trainer → experiment

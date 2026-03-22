# Learning Depth-Structured Parameterizations (Code Release)

This folder is a release-oriented code package for:

**Learning Depth-Structured Parameterizations for Efficient Optimization of Deep Quantum Circuits**

The notebook and modules are reorganized from `evaluation/final_3qubit_depth8.ipynb` into reusable components.

## What is included

### Core model and circuit code

- `src/depth_structured_pqc/quantum_layer.py`
  - `InputLayer`
  - `PQCCustomized`
  - Handles joining re-uploaded input symbols with trainable/generator parameters.

- `src/depth_structured_pqc/quantum_circuit.py`
  - PQC construction utilities
  - Data re-uploading blocks
  - Entanglement options (`CRX`, `CZ`, `CAN`)
  - Measurement creation

- `src/depth_structured_pqc/model.py`
  - `create_model(...)`
  - `compile_model(...)`
  - Thin high-level wrapper for building TFQ models

### Generator method code

- `src/depth_structured_pqc/generator.py`
  - `FourierGenerator`
  - `create_generator_model(...)`
  - Implements depth-conditioned parameterization:
    - `z_l = [1, tau_l, sin(pi * tau_l), cos(pi * tau_l)]`
    - `theta^(l) = W z_l + b + U_l`
  - Initialization from shallow block:
    - `b <- theta_shallow`
    - `W[:, 1] <- eps * theta_shallow`
    - `U <- 0`

### Evaluation pipeline (reorganized from depth8 notebook)

- `src/depth_structured_pqc/config.py`
  - Function benchmark configs
  - Shallow/deep PQC configs
  - Ansatz-list builder

- `src/depth_structured_pqc/datasets.py`
  - `prepare_dataset(...)`
  - Loads Fourier-function benchmark data (`functions/*.pickle`) with the same format as original project.

- `src/depth_structured_pqc/evaluation.py`
  - Shallow library training
  - Baselines (`Random`, `NearZero`, `Reuse`)
  - Generator evaluation
  - Depth sweep and ansatz sweep helpers
  - Optional gradient-norm tracking callback

- `notebooks/evaluation_generator.ipynb`
  - Clean driver notebook (no large in-cell implementation blocks)
  - Calls the above modules
  - Supports:
    - depth sweep
    - ansatz sweep
    - CSV export
- `run_benchmark.py`
  - CLI entry point for non-notebook execution
  - Reproduces depth/ansatz sweeps and writes CSV outputs

## Folder layout

```text
paper_release_depth_structured/
  README.md
  requirements.txt
  notebooks/
    evaluation_generator.ipynb
  src/
    depth_structured_pqc/
      __init__.py
      config.py
      datasets.py
      evaluation.py
      generator.py
      model.py
      quantum_circuit.py
      quantum_layer.py
      utils.py
```

## Dependencies

Install from this folder:

```bash
pip install -r requirements.txt
```

Main packages:
- `tensorflow`
- `tensorflow-quantum`
- `cirq`
- `numpy`
- `pandas`
- `joblib`
- `jupyter`

## Data requirement

The notebook expects benchmark files at:

```text
<learning_capability_root>/functions/*.pickle
```

This matches the original project format used by `final_3qubit_depth8.ipynb`.

For standalone release use, a `functions/` folder is included in this release directory.
If your local copy does not include `.pickle` files (only `overview.txt`), place the
original benchmark `.pickle` files into:

```text
paper_release_depth_structured/functions/
```

You can still run the pipeline without pickle files using synthetic data via CLI:
`python run_benchmark.py --synthetic`.

## How to run

1. Open `paper_release_depth_structured/notebooks/evaluation_generator.ipynb`.
2. Run all cells.
3. Choose `func_config`, depth list, and ansatz list in notebook cells.
4. Optional: save CSV outputs to `/results`.


## Important implementation notes

- Input `x` is re-uploaded via input symbols and is **not** part of trainable `theta`.
- Generator optimization is end-to-end through TFQ with Adam/MSE by default.
- `Reuse` baseline injects shallow parameters into the first deep block with small noise.



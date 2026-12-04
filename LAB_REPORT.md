# AI53 - MLOps Project Phase 1

**Author:** Moulaye Cheikh Oumar KOUNTA

## Environment setup

The project was configured on Windows 11 using Python 3.12.16 and uv.

All dependencies were installed using the provided `uv.lock` file. The environment check returned `SETUP PASS`, and the model test passed successfully.

The project uses the CPU version of PyTorch.

## Milestone 0 - Starter audit

Before modifying the source code, I inspected the project configuration and identified the following issues.

| File or component | Problem | Proposed solution |
|---|---|---|
| `src/reproducibility.py` | NumPy and PyTorch random seeds are not initialized. | Set the random seeds for all relevant libraries. |
| `src/reproducibility.py` | DataLoader workers and the shuffling generator are not seeded. | Implement worker seeding and use a seeded generator. |
| `src/validate_data.py` | Dataset validation is not implemented. Invalid or corrupted images may not be detected before training. | Check the dataset structure, classes, image counts and image integrity. |
| `data/raw/` | Raw data is not yet versioned with DVC. | Track the dataset with DVC and configure a data remote. |
| `dvc.yaml` | No automated pipeline is defined. | Create a DVC pipeline with validation, preparation, training and evaluation stages. |
| `src/provenance.py` | Information about the code, data and software environment is not fully recorded. | Generate a provenance manifest for each training run. |
| `src/train.py` | MLflow logging of parameters, metrics and artifacts is incomplete. | Record the required information during each training run. |
| `src/train.py` | The final PyTorch model is not yet logged with its signature and input example. | Log the model and its metadata in MLflow. |

### Engineering checkpoint 1

**Why is a working `model.pt` insufficient evidence that an experiment is reproducible?**

A working `model.pt` only contains the saved model. It does not provide enough information about the original dataset, source code, training parameters, random seeds or software versions used during training.

Without this information, another person may not be able to reproduce the experiment and obtain similar results.
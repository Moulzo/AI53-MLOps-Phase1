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

## Milestone 1 - Make training repeatable

### Environment management

- `pyproject.toml` defines the project requirements and Python dependencies.
- `uv.lock` records the exact dependency versions to ensure a consistent software environment.
- `.venv/` is the virtual environment containing Python and the installed dependencies.

### Random seed management

I completed `src/reproducibility.py` to initialize the random seeds of Python, NumPy and PyTorch.

I also configured CUDA and cuDNN when a GPU is available, implemented DataLoader worker seeding and created a seeded PyTorch generator for reproducible data shuffling.

### Test results

Before the implementation, the full test suite returned 11 passed and 8 failed tests.

After completing the reproducibility functions, I ran:

```bash
uv run --locked pytest -q tests/test_reproducibility.py
```

Result: `3 passed in 5.51s`.

All reproducibility tests passed successfully. The other incomplete functionalities will be implemented in the following milestones.

### Engineering checkpoint 2

**Does `random_state=42` guarantee bit-for-bit identical results on every CPU/GPU/software stack?**

No. Fixing the random seed improves reproducibility under the same conditions. However, differences in hardware, library versions, numerical precision and non-deterministic operations can still lead to different results.

## Milestone 2 - Extract and track the images

### Dataset acquisition

I extracted the dataset using the archives provided with the project. The SHA-256 checksums of all three archives were successfully verified.

The dataset contains 1,295 images distributed as follows:

| Class | Train | Validation | Test |
|---|---:|---:|---:|
| Angular leaf spot | 345 | 44 | 43 |
| Bean rust | 348 | 45 | 43 |
| Healthy | 341 | 44 | 42 |
| **Total** | **1034** | **133** | **128** |

All image counts match the expected values.

### Data versioning

I initialized DVC and tracked the `data/raw/` directory.

DVC generated the `data/raw.dvc` file containing the dataset hash and metadata.

I also configured a local DVC remote named `lab-data`, located outside the project directory.

The dataset directory hash is:

`2b62d5a2e86898b281d0136cef5fdf1c.dir`

### Engineering checkpoint 3

**What does the Git remote store?**

The Git remote stores source code, configuration files, documentation, commit history and DVC tracking files.

**What does the DVC remote store?**

The DVC remote stores the actual versioned data files, such as the raw dataset images.

**Does `git push` transfer DVC-managed raw images?**

No. Git only transfers the DVC tracking file. The actual images are transferred using `dvc push`.
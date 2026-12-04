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

## Milestone 3 - Implement a Core data-quality gate

I implemented the `validate_dataset()` function in `src/validate_data.py` to check the quality of the dataset before training.

The validator performs the following checks:

- Presence of the train, validation and test splits.
- Presence of exactly the three expected classes in each split.
- Correct number of images in each split.
- No empty class.
- Full decoding of every image using Pillow.

If a check fails, an exception is raised to stop the pipeline.

Non-image files are excluded from the image count. The generated JSON report is deterministic and does not contain timestamps.

### Test results

The following commands were executed:

```bash
uv run --locked pytest -q tests/test_data_validation.py tests/test_validation_contract.py
uv run --locked python -m src.validate_data
```

Results:

- Unit tests: `7 passed in 1.04s`.
- Dataset validation: `PASS`.

| Split | Expected images | Validated images | Status |
|---|---:|---:|---|
| Train | 1034 | 1034 | PASS |
| Validation | 133 | 133 | PASS |
| Test | 128 | 128 | PASS |
| **Total** | **1295** | **1295** | **PASS** |

The validation results are saved in `reports/data_quality.json`.

This quality gate helps detect invalid data before running the preparation and training stages.

## Milestone 4 - Design the DVC pipeline from scratch

I created a `dvc.yaml` file defining four stages:

| Stage | Role |
|---|---|
| `validate` | Check the quality of the raw dataset. |
| `prepare` | Resize the images and generate the dataset manifests. |
| `train` | Train the CNN using the training and validation datasets. |
| `evaluate` | Evaluate the selected MLflow model on the test dataset. |

Each stage declares its dependencies, parameters and outputs. The Python environment files are also included as dependencies.

### Pipeline design questions

**Should PREPARE depend on `reports/data_quality.json`?**

Yes. This dependency ensures that dataset validation is completed before data preparation.

**Should PREPARE also depend directly on `data/raw`?**

Yes. The preparation stage reads the raw images. Their content may change even if the data quality report remains identical.

**Which changes in `params.yaml` should make TRAIN run again?**

Changes to the image size, batch size, number of epochs, learning rate, dropout, random seed, augmentation, compute device or MLflow tracking settings should trigger training again.

**Why should EVALUATE track `selection.run_id`?**

The Run ID identifies the selected model stored in MLflow. If the selected Run ID changes, the final test results must be updated for the newly selected model.

**Which files contain scores that DVC should track as metrics?**

- `reports/train_summary.json`
- `reports/test_metrics.json`

### Pipeline verification

I checked the pipeline configuration using:

```bash
uv run --locked dvc stage list
uv run --locked dvc dag
```

All four stages were successfully recognized by DVC.

The dependency graph is:

```text
data/raw.dvc
   |     |
   v     |
validate |
   |     |
   v     v
   prepare
   /     \
train   evaluate
```

TRAIN and EVALUATE are separate branches. EVALUATE does not depend on the local training checkpoint because it loads the selected model from MLflow.

No training or evaluation was performed during this milestone.

## Milestone 5 - Record what each MLflow Run used

### Experiment provenance

I completed `src/provenance.py` to generate a manifest containing information about each training experiment.

The manifest records:

- Git commit SHA and working tree status.
- Training and validation data identity.
- Operating system and software versions.
- Execution device and random seed.
- Training and augmentation parameters.
- MLflow Run ID.

The manifest is saved in `reports/run_manifest.json` at the beginning of each training Run.

### MLflow integration

I completed the MLflow logging in `src/train.py`.

Each training Run records:

- Training parameters.
- The training dataset as an MLflow Dataset input.
- Training loss, validation loss, validation accuracy and validation macro-F1 at each epoch.
- Total training time.
- Training curves, training summary and provenance manifest as artifacts.
- The final PyTorch model with its signature, input example and metadata.

The test dataset is not used during training or model selection.

### Test results

I executed the full test suite:

```bash
uv run --locked pytest -q
```

Result: `19 passed`.

All provided tests now pass. The MLflow integration will be checked during the first training Run in Milestone 6.

### Engineering checkpoint 4

**What do Git, DVC and MLflow each record about a training Run?**

- **Git:** Records the source code, configuration and commit history.
- **DVC:** Records data versions, pipeline dependencies and versioned outputs.
- **MLflow:** Records experiment parameters, metrics, provenance, artifacts and trained models.
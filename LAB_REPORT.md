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

## Milestone 6 - Predict which stages need to run again

### Predicted pipeline behavior

The following predictions assume that all pipeline outputs are initially up to date and that the selected Run ID remains unchanged.

| Change | VALIDATE | PREPARE | TRAIN | EVALUATE |
|---|---|---|---|---|
| Change `train.learning_rate` | REUSED | REUSED | RERUN | REUSED |
| Change `data.image_size` | REUSED | RERUN | RERUN | NEEDS UPDATE |
| Edit `src/validate_data.py` without changing the quality report | RERUN | REUSED | REUSED | REUSED |
| Edit only `README.md` | REUSED | REUSED | REUSED | REUSED |

### Engineering checkpoint 5

Changing the learning rate only affects TRAIN because this parameter is not used by the other stages. EVALUATE uses the previously selected MLflow Run, which remains unchanged.

Modifying `src/validate_data.py` triggers VALIDATE because the source file is a dependency of this stage. However, if the generated quality report remains unchanged, the inputs of PREPARE and the following stages remain the same.

Changing the image size affects preprocessing and training. The previous test results also need to be updated, and the selected model must be compatible with the new image size.

### Model selection criteria

The primary model selection metric will be validation Macro-F1 because it gives equal importance to all three classes.

In case of a tie, validation accuracy will be used. If both scores are identical, the model with the shorter training time will be preferred.

Only final-epoch validation scores will be considered.

### Learning rate hypothesis

Reducing the learning rate from 0.001 to 0.0003 may make training more stable. However, it may also slow down convergence and result in lower validation scores with only four epochs.

### Run A - Baseline

The baseline model was trained using the default configuration.

| Parameter | Value |
|---|---|
| Image size | 96 |
| Batch size | 32 |
| Epochs | 4 |
| Learning rate | 0.001 |
| Dropout | 0.30 |
| Random state | 42 |
| Augmentation | False |
| Device | CPU |

The final-epoch results were:

| Metric | Value |
|---|---:|
| Training loss | 0.8669 |
| Validation loss | 0.8327 |
| Validation accuracy | 0.6541 |
| Validation Macro-F1 | 0.6416 |
| Training time | 29.53 s |

MLflow Run ID: `9f05662485724ed1be6ecfeeed45ec75`

Both training and validation losses decreased during training. Validation Macro-F1 reached its highest value at epoch 3, but the final-epoch score is used because the saved model corresponds to epoch 4.

### Observed pipeline behavior

| Experiment | VALIDATE | PREPARE | TRAIN | EVALUATE |
|---|---|---|---|---|
| Initial Run A | RERUN | RERUN | RERUN | NOT RUN |
| No changes | REUSED | REUSED | REUSED | NOT RUN |
| Add a comment to the validator | RERUN | REUSED | REUSED | NOT RUN |

#### Experiment 1 - No changes

```text
Stage 'validate' didn't change, skipping
Stage 'prepare' didn't change, skipping
Stage 'train' didn't change, skipping
Data and pipelines are up to date.
```

All stages were skipped because their dependencies and outputs remained unchanged.

#### Experiment 2 - Validator modification

```text
Running stage 'validate':
> uv run --locked python -m src.validate_data
Updating lock file 'dvc.lock'
Stage 'prepare' didn't change, skipping
Stage 'train' didn't change, skipping
```

VALIDATE was executed again because its source code changed. However, the generated quality report remained identical, so PREPARE and TRAIN were skipped.

Both experiments confirmed the predicted pipeline behavior.

### Run B - Lower learning rate

For Run B, I changed only the learning rate from 0.001 to 0.0003. All other training parameters remained unchanged.

The final-epoch results were:

| Metric | Value |
|---|---:|
| Training loss | 0.9198 |
| Validation loss | 0.8927 |
| Validation accuracy | 0.6165 |
| Validation Macro-F1 | 0.6091 |
| Training time | 19.79 s |

MLflow Run ID: `d5c67c68f0c845aeb0ec7b4f1883f97e`

The training data identity remained the same as in Run A.

Both training and validation losses decreased during the four epochs. However, the lower learning rate resulted in slower convergence and lower final validation scores compared to the baseline.

### Experiment 3 - Learning rate modification

```text
Stage 'validate' didn't change, skipping
Stage 'prepare' didn't change, skipping
Running stage 'train':
> uv run --locked python -m src.train
Updating lock file 'dvc.lock'
```

Only TRAIN was executed again because the learning rate is exclusively a parameter of this stage.

### Final observed pipeline behavior

| Experiment | VALIDATE | PREPARE | TRAIN | EVALUATE |
|---|---|---|---|---|
| Initial Run A | RERUN | RERUN | RERUN | NOT RUN |
| No changes | REUSED | REUSED | REUSED | NOT RUN |
| Validator comment | RERUN | REUSED | REUSED | NOT RUN |
| Learning rate change | REUSED | REUSED | RERUN | NOT RUN |

All observed recomputation results matched our predictions for the tested scenarios. DVC successfully avoided unnecessary computations.

## Milestone 7 - Compare three controlled runs

### Run C hypothesis

For Run C, I restored the baseline learning rate of 0.001 and increased the dropout from 0.30 to 0.50.

A higher dropout may reduce overfitting by preventing the model from relying too much on specific neurons. However, it may also make learning more difficult and reduce validation performance when the model is trained for only four epochs.

All other parameters remain identical to Run A.

### Comparison of the three runs

All three models were trained using the same dataset, random seed, number of epochs and software environment.

The results at the final epoch are presented below.

| Run | Controlled change | Validation Accuracy | Validation Macro-F1 | Training time | MLflow Run ID |
|---|---|---:|---:|---:|---|
| A | Baseline | 0.6541 | 0.6416 | 29.53 s | `9f05662485724ed1be6ecfeeed45ec75` |
| B | Learning rate = 0.0003 | 0.6165 | 0.6091 | 19.79 s | `d5c67c68f0c845aeb0ec7b4f1883f97e` |
| C | Dropout = 0.50 | 0.6241 | 0.6139 | 33.63 s | `7877982362ca4a8bbcb51f6c5ed33cbb` |

### Analysis

Run B obtained lower validation accuracy and Macro-F1 than Run A. This supports the hypothesis that a lower learning rate can slow convergence when the number of epochs is limited.

Run C also obtained lower final validation scores than Run A. Increasing the dropout did not improve validation performance in this experiment.

The baseline configuration obtained the best validation Macro-F1 and accuracy.

However, these results are based on a single random seed, four training epochs and a small validation dataset. Therefore, they are not sufficient to conclude that the baseline configuration is always better.

### Engineering checkpoint 6

**Why did you choose Macro-F1 as the primary metric for this three-class problem?**

Macro-F1 computes the F1-score for each class and gives them equal importance. It considers both precision and recall, making it useful for evaluating the classification of healthy and diseased leaves.

**Why should the test set only be used after choosing a model?**

The test set must remain independent of model selection. Using it to compare or optimize models could introduce bias and make the final evaluation less reliable.

## Milestone 8 - Select and test one model

### Model selection

I selected Run A using the model selection criteria defined in Milestone 6.

Selected MLflow Run ID:

`9f05662485724ed1be6ecfeeed45ec75`

Run A achieved the highest final validation Macro-F1 (0.6416) and validation accuracy (0.6541) among the three candidates.

The baseline was selected even though Run B had a shorter training time, because validation Macro-F1 was our primary selection metric.

A limitation of this selection is that the comparison was performed using only one random seed and four epochs.

The selected Run ID was added to `params.yaml` before running the final test evaluation.

### Final test evaluation

The final evaluation was executed using:

```bash
uv run --locked dvc repro evaluate
```

DVC reused the VALIDATE and PREPARE stages. TRAIN was not executed, and EVALUATE loaded the selected model directly from MLflow.

Selected Run ID: `9f05662485724ed1be6ecfeeed45ec75`

The model was evaluated on 128 independent test images.

| Metric | Validation | Test |
|---|---:|---:|
| Accuracy | 0.6541 | 0.6484 |
| Macro-F1 | 0.6416 | 0.6445 |

The model correctly classified 83 out of 128 test images.

The test results are close to the validation results, suggesting consistent performance on both datasets. However, the overall classification performance remains limited.

The evaluation outputs are saved in:

- `reports/test_metrics.json`
- `reports/test_confusion_matrix.png`

The test dataset was not used for training or model selection.

## Conclusion

During this project, I implemented a reproducible and traceable machine learning pipeline using Git, uv, DVC, PyTorch and MLflow.

The dataset was versioned and validated before training. DVC managed the pipeline dependencies and avoided unnecessary computations. MLflow recorded the training parameters, metrics, provenance, artifacts and trained models.

Three controlled experiments were performed. The baseline model was selected based on its validation Macro-F1 and evaluated on an independent test dataset.

This project demonstrated the importance of reproducibility, data quality, experiment tracking and automated pipelines in machine learning projects.
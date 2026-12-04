from __future__ import annotations

import hashlib
import json
import platform
import subprocess
from importlib.metadata import version
from pathlib import Path

import torch


def training_data_identity(
    train_manifest: Path = Path("data/processed/manifests/train.csv"),
    validation_manifest: Path = Path("data/processed/manifests/validation.csv"),
) -> str:
    """Return a deterministic identity for the training + validation manifests.

    This helper is provided because the final evaluator uses the same identity
    to verify that the selected MLflow Run matches the current prepared data.
    Do not hard-code the value.
    """
    paths = (train_manifest, validation_manifest)
    if any(not path.exists() for path in paths):
        return "unavailable"

    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _git_output(*args: str) -> str | None:
    try:
        result = subprocess.run(
            ["git", *args], check=True, capture_output=True, text=True, encoding="utf-8"
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip()


def build_run_manifest(params: dict, device: str, mlflow_run_id: str) -> dict:
    """Build experiment provenance metadata."""
    commit = _git_output("rev-parse", "HEAD")
    status = _git_output("status", "--porcelain", "--untracked-files=all")
    train = params["train"]
    return {
        "git": {"commit": commit, "dirty": None if status is None else bool(status)},
        "data": {"training_data_identity": training_data_identity()},
        "environment": {
            "os": platform.system(),
            "platform": platform.platform(),
            "python": platform.python_version(),
            "torch": version("torch"),
            "torchvision": version("torchvision"),
            "dvc": version("dvc"),
            "mlflow": version("mlflow"),
            "cuda_runtime": torch.version.cuda,
        },
        "execution": {
            "device": str(device),
            "random_state": train["random_state"],
            "mlflow_run_id": mlflow_run_id,
        },
        "configuration": {
            "image_size": params["data"]["image_size"],
            "batch_size": train["batch_size"],
            "epochs": train["epochs"],
            "learning_rate": train["learning_rate"],
            "dropout": train["dropout"],
            "augmentation": dict(params["augmentation"]),
        },
    }


def write_run_manifest(params: dict, device: str, mlflow_run_id: str, path: Path) -> dict:
    manifest = build_run_manifest(params, device, mlflow_run_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return manifest

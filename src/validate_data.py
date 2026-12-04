from __future__ import annotations

import json
from pathlib import Path
from PIL import Image

EXPECTED_SPLITS = {"train": 1034, "validation": 133, "test": 128}
EXPECTED_CLASSES = {"angular_leaf_spot", "bean_rust", "healthy"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

# Validate dataset structure and image integrity before preprocessing.
def validate_dataset(raw_root: Path) -> dict:
    """Validate the raw dataset and return a deterministic quality report.

    Required Core checks:
      1. required splits exist;
      2. exactly the expected classes exist in every split;
      3. expected image counts are present;
      4. every image can be fully decoded by Pillow (`Image.load()` or equivalent);
      5. no split or class is empty.

    The report must not contain timestamps because it is a DVC output.
    """
    classes = sorted(EXPECTED_CLASSES)
    splits = {}
    for split, expected_count in EXPECTED_SPLITS.items():
        split_dir = raw_root / split
        if not split_dir.is_dir():
            raise FileNotFoundError(f"Missing dataset split directory: {split_dir}")

        present_classes = {path.name for path in split_dir.iterdir() if path.is_dir()}
        if present_classes != EXPECTED_CLASSES:
            raise RuntimeError(
                f"Unexpected classes in {split_dir}: expected {classes}, "
                f"found {sorted(present_classes)}"
            )

        class_counts = {}
        for class_name in classes:
            class_dir = split_dir / class_name
            image_paths = sorted(
                path for path in class_dir.rglob("*")
                if path.suffix.lower() in IMAGE_EXTENSIONS and path.is_file()
            )
            if not image_paths:
                raise RuntimeError(f"No images in class directory: {class_dir}")

            for path in image_paths:
                try:
                    with Image.open(path) as image:
                        image.load()
                except OSError as exc:
                    raise OSError(f"Cannot decode image {path}: {exc}") from exc
            class_counts[class_name] = len(image_paths)

        count = sum(class_counts.values())
        if count != expected_count:
            raise RuntimeError(
                f"Wrong image count in {split_dir}: expected {expected_count}, found {count}"
            )
        splits[split] = {"total_images": count, "class_counts": class_counts}

    return {
        "status": "PASS",
        "classes": classes,
        "splits": splits,
        "total_images": sum(split["total_images"] for split in splits.values()),
    }


def main() -> None:
    report = validate_dataset(Path("data/raw"))
    Path("reports").mkdir(exist_ok=True)
    Path("reports/data_quality.json").write_text(
        json.dumps(report, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

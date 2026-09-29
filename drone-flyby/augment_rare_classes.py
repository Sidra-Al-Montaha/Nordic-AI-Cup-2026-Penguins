from pathlib import Path

import cv2
import numpy as np

# Point directly to your balanced dataset train folders
IMAGES = Path("training/yolo_views_balanced/images/train")
LABELS = Path("training/yolo_views_balanced/labels/train")

# Class numbers matching your data.yaml
WEAK_CLASSES = {
    0,   # hangar
    4,   # large_tower
    5,   # medium_launcher
    6,   # medium_plane
    7,   # mine_roller
    9,   # small_plane
    14,  # jammer
}


def read_labels(label_path):
    rows = []
    for line in label_path.read_text().splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        class_id = int(parts[0])
        x_center, y_center, width, height = map(float, parts[1:])
        rows.append((class_id, x_center, y_center, width, height))
    return rows


def write_labels(label_path, rows, flipped):
    lines = []
    for class_id, x_center, y_center, width, height in rows:
        if flipped:
            x_center = 1.0 - x_center
        lines.append(
            f"{class_id} {x_center:.6f} {y_center:.6f} "
            f"{width:.6f} {height:.6f}"
        )
    label_path.write_text("\n".join(lines) + "\n")


created = 0
source_images = sorted(IMAGES.glob("*.png"))

for image_path in source_images:
    if "__rare_" in image_path.stem:
        continue

    label_path = LABELS / f"{image_path.stem}.txt"
    if not label_path.exists():
        continue

    rows = read_labels(label_path)
    if not any(class_id in WEAK_CLASSES for class_id, *_ in rows):
        continue

    image = cv2.imread(str(image_path))
    if image is None:
        continue

    variants = [
        ("flip", cv2.flip(image, 1), True),
        (
            "bright",
            cv2.convertScaleAbs(image, alpha=1.15, beta=12),
            False,
        ),
        (
            "flip_bright",
            cv2.convertScaleAbs(cv2.flip(image, 1), alpha=0.85, beta=-10),
            True,
        ),
    ]

    for variant_name, variant_image, flipped in variants:
        new_stem = f"{image_path.stem}__rare_{variant_name}"
        new_image_path = IMAGES / f"{new_stem}.png"
        new_label_path = LABELS / f"{new_stem}.txt"

        cv2.imwrite(str(new_image_path), variant_image)
        write_labels(new_label_path, rows, flipped)
        created += 1

print(f"Created {created} extra rare-class training views.")

import json
from collections import Counter
from pathlib import Path

import cv2


# This order must match the class order used everywhere else.
CLASS_NAMES = [
    "hangar",
    "helicopter",
    "jet_plane",
    "large_launcher",
    "large_tower",
    "medium_launcher",
    "medium_plane",
    "mine_roller",
    "small_launcher",
    "small_plane",
    "small_tower",
    "ta-ta",
    "tank",
    "condor",
    "jammer",
    "spacecraft",
]

CLASS_TO_ID = {name: index for index, name in enumerate(CLASS_NAMES)}

SOURCE_IMAGES = Path("src/helsinki/images")
SOURCE_ANNOTATIONS = Path("src/helsinki/annotations")

# Updated output folder to keep this balanced dataset separate
OUTPUT_ROOT = Path("training/yolo_views_balanced")

SOURCE_WIDTH = 3840
SOURCE_HEIGHT = 2160
VIEW_WIDTH = 960
VIEW_HEIGHT = 540

LEVEL_SIZES = {
    0: (3840, 2160),
    1: (1920, 1080),
    2: (960, 540),
}

# Spread-out validation frames to ensure all classes are represented in both sets
validation_frames = {4, 9, 14, 19, 24}
train_frames = [frame for frame in range(25) if frame not in validation_frames]


def crop_region(level, center_x, center_y):
    """Return the source-pixel crop for one legal camera view."""
    crop_width, crop_height = LEVEL_SIZES[level]
    half_width = crop_width // 2
    half_height = crop_height // 2

    x1 = center_x - half_width
    y1 = center_y - half_height
    x2 = center_x + half_width
    y2 = center_y + half_height

    return x1, y1, x2, y2


def clamp_center(level, center_x, center_y):
    """Keep a requested centre inside the source-frame camera bounds."""
    crop_width, crop_height = LEVEL_SIZES[level]
    half_width = crop_width // 2
    half_height = crop_height // 2

    minimum_x = half_width
    maximum_x = SOURCE_WIDTH - half_width
    minimum_y = half_height
    maximum_y = SOURCE_HEIGHT - half_height

    center_x = max(minimum_x, min(maximum_x, int(round(center_x))))
    center_y = max(minimum_y, min(maximum_y, int(round(center_y))))

    return center_x, center_y


def fully_inside(box, region):
    """Return True only when the complete object is visible in this crop."""
    x1, y1, x2, y2 = box
    region_x1, region_y1, region_x2, region_y2 = region

    return (
        x1 >= region_x1
        and y1 >= region_y1
        and x2 <= region_x2
        and y2 <= region_y2
    )


def yolo_line(annotation, region):
    """Convert one source-pixel box into a YOLO box local to this camera view."""
    object_id = annotation["object_id"]
    class_id = CLASS_TO_ID[object_id]

    x1, y1, x2, y2 = annotation["bbox"]
    region_x1, region_y1, region_x2, region_y2 = region

    region_width = region_x2 - region_x1
    region_height = region_y2 - region_y1

    center_x = (((x1 + x2) / 2) - region_x1) / region_width
    center_y = (((y1 + y2) / 2) - region_y1) / region_height
    width = (x2 - x1) / region_width
    height = (y2 - y1) / region_height

    return (
        f"{class_id} {center_x:.6f} {center_y:.6f} "
        f"{width:.6f} {height:.6f}"
    )


def save_view(image, annotations, level, center_x, center_y, split, name, counts):
    """Render one evaluator-like camera image and its matching YOLO labels."""
    region = crop_region(level, center_x, center_y)
    x1, y1, x2, y2 = region

    crop = image[y1:y2, x1:x2]

    if crop.shape[1] != VIEW_WIDTH or crop.shape[0] != VIEW_HEIGHT:
        crop = cv2.resize(
            crop,
            (VIEW_WIDTH, VIEW_HEIGHT),
            interpolation=cv2.INTER_AREA,
        )

    image_path = OUTPUT_ROOT / "images" / split / f"{name}.png"
    label_path = OUTPUT_ROOT / "labels" / split / f"{name}.txt"

    # Ensure output directories exist
    image_path.parent.mkdir(parents=True, exist_ok=True)
    label_path.parent.mkdir(parents=True, exist_ok=True)

    if not cv2.imwrite(str(image_path), crop):
        raise RuntimeError(f"Could not write {image_path}")

    lines = []
    for annotation in annotations:
        if fully_inside(annotation["bbox"], region):
            lines.append(yolo_line(annotation, region))
            counts[annotation["object_id"]] += 1

    label_path.write_text("\n".join(lines) + ("\n" if lines else ""))


def build_views_for_frame(frame, split, totals, class_counts):
    """Create Level 0, Level 1 grid, and object-centred Level 2 views."""
    image_path = SOURCE_IMAGES / f"frame_{frame:06d}.png"
    annotation_path = SOURCE_ANNOTATIONS / f"frame_{frame:06d}.json"

    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"Could not read {image_path}")

    data = json.loads(annotation_path.read_text())
    annotations = data["annotations"]

    # Level 0: the full source frame.
    save_view(
        image=image,
        annotations=annotations,
        level=0,
        center_x=1920,
        center_y=1080,
        split=split,
        name=f"frame_{frame:06d}_l0",
        counts=class_counts,
    )
    totals["l0"] += 1

    # Level 1: a 3x3 grid that covers the source frame.
    for center_y in (540, 1080, 1620):
        for center_x in (960, 1920, 2880):
            save_view(
                image=image,
                annotations=annotations,
                level=1,
                center_x=center_x,
                center_y=center_y,
                split=split,
                name=f"frame_{frame:06d}_l1_x{center_x}_y{center_y}",
                counts=class_counts,
            )
            totals["l1"] += 1

    # Level 2: one close-up view centred on every annotated object.
    for object_index, annotation in enumerate(annotations):
        x1, y1, x2, y2 = annotation["bbox"]
        object_center_x = (x1 + x2) / 2
        object_center_y = (y1 + y2) / 2

        center_x, center_y = clamp_center(
            level=2,
            center_x=object_center_x,
            center_y=object_center_y,
        )

        save_view(
            image=image,
            annotations=annotations,
            level=2,
            center_x=center_x,
            center_y=center_y,
            split=split,
            name=(
                f"frame_{frame:06d}_l2_object{object_index}"
                f"_x{center_x}_y{center_y}"
            ),
            counts=class_counts,
        )
        totals["l2"] += 1


def build_split(frames, split):
    totals = Counter()
    class_counts = Counter()

    for frame in frames:
        build_views_for_frame(frame, split, totals, class_counts)

    total_views = totals["l0"] + totals["l1"] + totals["l2"]

    print()
    print(f"{split} complete")
    print(f"  Level 0 views: {totals['l0']}")
    print(f"  Level 1 views: {totals['l1']}")
    print(f"  Level 2 views: {totals['l2']}")
    print(f"  Total views:   {total_views}")
    print("  Labeled objects by class:")

    for class_name in CLASS_NAMES:
        print(f"    {class_name:16} {class_counts[class_name]}")


build_split(train_frames, "train")
build_split(validation_frames, "val")

print()
print("Finished creating balanced camera-view training data.")

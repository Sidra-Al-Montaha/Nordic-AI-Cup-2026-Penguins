from pathlib import Path
from collections import defaultdict
import re

LABEL_DIR = Path("training/yolo_views_balanced/labels/train")
IMAGE_DIR = Path("training/yolo_views_balanced/images/train")

CLASS_NAMES = [
    "condor",
    "hangar",
    "helicopter",
    "jammer",
    "jet_plane",
    "large_launcher",
    "large_tower",
    "medium_launcher",
    "medium_plane",
    "mine_roller",
    "small_launcher",
    "small_plane",
    "small_tower",
    "spacecraft",
    "ta-ta",
    "tank",
]

# Store which frame/level/center contains each class.
coverage = defaultdict(list)

for label_file in LABEL_DIR.glob("*.txt"):

    # Find corresponding image filename.
    image_file = IMAGE_DIR / (label_file.stem + ".png")

    if not image_file.exists():
        continue

    name = image_file.stem

    # Extract frame, level, and camera center.
    match = re.search(
        r"frame_(\d+)_l(\d+)(?:_x(\d+)_y(\d+))?",
        name
    )

    if not match:
        continue

    frame = int(match.group(1))
    level = int(match.group(2))

    if match.group(3):
        center_x = int(match.group(3))
        center_y = int(match.group(4))
    else:
        center_x = 1920
        center_y = 1080

    with open(label_file) as f:
        lines = [line.strip() for line in f if line.strip()]

    classes_in_view = set()

    for line in lines:
        class_index = int(line.split()[0])

        if 0 <= class_index < len(CLASS_NAMES):
            classes_in_view.add(CLASS_NAMES[class_index])

    for class_name in classes_in_view:
        coverage[class_name].append(
            (frame, level, center_x, center_y, name)
        )


print("\nOBJECT COVERAGE")
print("=" * 80)

for class_name in CLASS_NAMES:

    print(f"\n{class_name}")
    print("-" * len(class_name))

    entries = coverage[class_name]

    # Remove duplicate augmentation views.
    unique = set(
        (frame, level, center_x, center_y)
        for frame, level, center_x, center_y, _ in entries
    )

    for frame, level, center_x, center_y in sorted(unique):
        print(
            f"frame={frame:2d}  "
            f"L{level}  "
            f"center=({center_x:4d},{center_y:4d})"
        )


print("\n\nBEST LEVEL-1 CAMERA VIEWS")
print("=" * 80)

view_classes = defaultdict(set)

for class_name, entries in coverage.items():
    for frame, level, center_x, center_y, name in entries:
        if level == 1:
            key = (frame, center_x, center_y)
            view_classes[key].add(class_name)

results = []

for view, classes in view_classes.items():
    results.append((len(classes), view, sorted(classes)))

results.sort(reverse=True)

for count, (frame, center_x, center_y), classes in results[:30]:
    print(
        f"frame={frame:2d}  "
        f"center=({center_x:4d},{center_y:4d})  "
        f"objects={count:2d}  "
        f"{', '.join(classes)}"
    )

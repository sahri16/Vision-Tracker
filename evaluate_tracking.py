
import argparse
import pathlib
import time

import cv2
import numpy as np
import pandas as pd
import motmetrics as mm

from ultralytics import YOLO


# 1. Command-line arguments
parser = argparse.ArgumentParser()

parser.add_argument("sequence")
parser.add_argument("--model", default="yolo11n.pt")
parser.add_argument("--tracker", default="bytetrack.yaml")
parser.add_argument("--imgsz", type=int, default=640)
parser.add_argument("--conf", type=float, default=0.25)
parser.add_argument("--max-frames", type=int, default=0)

args = parser.parse_args()


# 2. NumPy-compatible IoU distance
def iou_distance(gt_boxes, pred_boxes):

    gt_boxes = np.asarray(gt_boxes, dtype=float)
    pred_boxes = np.asarray(pred_boxes, dtype=float)

    if len(gt_boxes) == 0 or len(pred_boxes) == 0:
        return np.empty((len(gt_boxes), len(pred_boxes)))

    a = gt_boxes[:, None, :]
    b = pred_boxes[None, :, :]

    top_left = np.maximum(a[..., :2], b[..., :2])

    bottom_right = np.minimum(
        a[..., :2] + a[..., 2:],
        b[..., :2] + b[..., 2:]
    )

    overlap = np.maximum(bottom_right - top_left, 0)

    intersection = overlap[..., 0] * overlap[..., 1]

    area_a = a[..., 2] * a[..., 3]
    area_b = b[..., 2] * b[..., 3]

    union = area_a + area_b - intersection

    iou = np.divide(
        intersection,
        union,
        out=np.zeros_like(intersection),
        where=union > 0
    )

    distance = 1 - iou
    distance[iou < 0.5] = np.nan

    return distance


# 3. Load dataset
root = pathlib.Path(args.sequence)

gt_path = root / "gt" / "gt.txt"

if not gt_path.exists():
    raise FileNotFoundError(gt_path)

gt = np.loadtxt(
    gt_path,
    delimiter=",",
    ndmin=2
)

files = sorted(
    (root / "img1").glob("*.jpg"),
    key=lambda f: int(f.stem)
)

if not files:
    raise ValueError("Missing sequence images")

if args.max_frames > 0:
    files = files[:args.max_frames]


# 4. Load model and accumulator
model = YOLO(args.model)

acc = mm.MOTAccumulator(auto_id=True)

print("Model:", args.model)
print("Tracker:", args.tracker)
print("Sequence:", root.name)
print("Total frames:", len(files))

start = time.perf_counter()


# 5. Process each frame
for index, file in enumerate(files, start=1):

    frame_number = int(file.stem)

    image = cv2.imread(str(file))

    if image is None:
        raise ValueError(f"Cannot read image: {file}")

    # Ground-truth pedestrians
    g = gt[
        (gt[:, 0] == frame_number) &
        (gt[:, 6] == 1) &
        (gt[:, 7] == 1)
    ]

    # Object tracking
    result = model.track(
        image,
        persist=True,
        tracker=args.tracker,
        classes=[0],
        conf=args.conf,
        imgsz=args.imgsz,
        device="cpu",
        verbose=False
    )[0]

    boxes = result.boxes

    if boxes.id is not None:

        ids = boxes.id.int().cpu().tolist()

        predicted_boxes = boxes.xywh.cpu().numpy().copy()

        # Convert center coordinates to top-left
        predicted_boxes[:, :2] -= (
            predicted_boxes[:, 2:] / 2
        )

    else:

        ids = []
        predicted_boxes = np.empty((0, 4))

    # Match predictions with ground truth
    distance = iou_distance(
        g[:, 2:6],
        predicted_boxes
    )

    acc.update(
        g[:, 1].astype(int).tolist(),
        ids,
        distance
    )

    if index % 25 == 0 or index == len(files):

        print(f"Processed {index}/{len(files)} frames")


# 6. Calculate FPS
elapsed = time.perf_counter() - start
fps = len(files) / elapsed


# 7. Calculate tracking metrics
metrics = mm.metrics.create()

summary = metrics.compute(
    acc,
    metrics=[
        "mota",
        "idf1",
        "num_switches",
        "precision",
        "recall",
        "num_false_positives",
        "num_misses"
    ],
    name="Result"
)

summary["fps"] = fps
summary["frames"] = len(files)
summary["model"] = args.model
summary["tracker"] = args.tracker
summary["sequence"] = root.name
summary["imgsz"] = args.imgsz
summary["confidence"] = args.conf

print("\nTRACKING EVALUATION RESULTS")
print(summary.to_string())


# 8. Save CSV report
output_dir = pathlib.Path("runs/tracking")
output_dir.mkdir(parents=True, exist_ok=True)

model_name = pathlib.Path(args.model).stem
tracker_name = pathlib.Path(args.tracker).stem

output_file = output_dir / (
    f"{root.name}_{model_name}_{tracker_name}"
    f"_{len(files)}frames.csv"
)

summary.to_csv(output_file, index=False)

print("\nFPS:", round(fps, 2))
print("Results saved to:", output_file)

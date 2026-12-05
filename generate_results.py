
from pathlib import Path

import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


# ==========================================
# 1. Output directories
# ==========================================

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
GRAPHS = RESULTS / "graphs"

RESULTS.mkdir(exist_ok=True)
GRAPHS.mkdir(exist_ok=True)


# ==========================================
# 2. Recorded detection experiment results
# Source: actual validation terminal logs
# ==========================================

detection = pd.DataFrame(
    [
        ["COCO8", "YOLO11n", 57.0, 85.0, 86.1, 63.7, 262.0],
        ["COCO8", "YOLO11s", 93.5, 78.7, 94.0, 75.1, 963.4],
        ["COCO8", "YOLO11m", 76.6, 96.6, 94.7, 77.5, 1959.3],

        ["COCO128", "YOLO11n", 66.8, 59.8, 67.8, 51.1, 209.7],
        ["COCO128", "YOLO11s", 78.3, 66.1, 75.6, 57.9, 379.3],
        ["COCO128", "YOLO11m", 80.9, 68.7, 80.0, 62.5, 1093.0],
    ],
    columns=[
        "Dataset",
        "Model",
        "Precision",
        "Recall",
        "mAP50",
        "mAP50-95",
        "Inference_ms"
    ]
)

detection.to_csv(
    RESULTS / "detection_results.csv",
    index=False
)


# ==========================================
# 3. Read actual tracking CSV files
# ==========================================

tracking_files = sorted(
    (ROOT / "runs" / "tracking").glob(
        "MOT17-02-FRCNN_yolo11*_100frames.csv"
    )
)

if len(tracking_files) != 6:
    raise ValueError(
        f"Expected 6 tracking CSV files, "
        f"found {len(tracking_files)}"
    )

tracking = pd.concat(
    [pd.read_csv(file) for file in tracking_files],
    ignore_index=True
)

tracking["model"] = tracking["model"].map(
    lambda x: Path(x).stem.upper()
)

tracking["tracker"] = tracking["tracker"].map(
    {
        "bytetrack.yaml": "ByteTrack",
        "botsort.yaml": "BoT-SORT"
    }
)

percentage_metrics = [
    "mota",
    "idf1",
    "precision",
    "recall"
]

for metric in percentage_metrics:
    tracking[metric] = tracking[metric] * 100

tracking.to_csv(
    RESULTS / "tracking_results.csv",
    index=False,
    float_format="%.4f"
)


# ==========================================
# 4. Graph configuration
# ==========================================

plt.style.use("seaborn-v0_8-whitegrid")

COLORS = ["#2563EB", "#14B8A6"]

MODEL_ORDER = [
    "YOLO11N",
    "YOLO11S",
    "YOLO11M"
]


def save_graph(ax, title, ylabel, filename):

    ax.set_title(
        title,
        fontsize=15,
        fontweight="bold",
        pad=18
    )

    ax.set_ylabel(ylabel)
    ax.set_xlabel("Model")
    ax.tick_params(axis="x", rotation=0)

    for container in ax.containers:
        ax.bar_label(
            container,
            fmt="%.2f",
            padding=3,
            fontsize=9
        )

    ax.margins(y=0.15)

    fig = ax.get_figure()
    fig.tight_layout()

    fig.savefig(
        GRAPHS / filename,
        dpi=300,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close(fig)

    print("Graph saved:", filename)


# ==========================================
# 5. Detection comparison graphs
# ==========================================

detection_metrics = {
    "Precision": "detection_precision.png",
    "Recall": "detection_recall.png",
    "mAP50": "detection_map50.png",
    "mAP50-95": "detection_map50_95.png",
    "Inference_ms": "detection_inference_time.png"
}

for metric, filename in detection_metrics.items():

    table = detection.pivot(
        index="Model",
        columns="Dataset",
        values=metric
    )

    table = table.reindex(
        ["YOLO11n", "YOLO11s", "YOLO11m"]
    )

    table = table[["COCO8", "COCO128"]]

    ax = table.plot(
        kind="bar",
        figsize=(10, 6),
        color=COLORS,
        width=0.65
    )

    ylabel = (
        "Inference Time (ms)"
        if metric == "Inference_ms"
        else f"{metric} (%)"
    )

    save_graph(
        ax,
        f"Object Detection: {metric} Comparison",
        ylabel,
        filename
    )


# ==========================================
# 6. Tracking comparison graphs
# ==========================================

tracking_metrics = {
    "mota": ("MOTA (%)", "tracking_mota.png"),
    "idf1": ("IDF1 (%)", "tracking_idf1.png"),
    "precision": ("Precision (%)", "tracking_precision.png"),
    "recall": ("Recall (%)", "tracking_recall.png"),
    "num_switches": ("ID Switches", "tracking_id_switches.png"),
    "num_false_positives": (
        "False Positives",
        "tracking_false_positives.png"
    ),
    "num_misses": (
        "Missed Instances",
        "tracking_misses.png"
    ),
    "fps": ("FPS", "tracking_fps.png")
}

for metric, (label, filename) in tracking_metrics.items():

    table = tracking.pivot(
        index="model",
        columns="tracker",
        values=metric
    )

    table = table.reindex(MODEL_ORDER)
    table = table[["ByteTrack", "BoT-SORT"]]

    ax = table.plot(
        kind="bar",
        figsize=(10, 6),
        color=COLORS,
        width=0.65
    )

    save_graph(
        ax,
        f"Multi-Object Tracking: {label} Comparison",
        label,
        filename
    )


# ==========================================
# 7. Accuracy-speed trade-off
# ==========================================

fig, ax = plt.subplots(figsize=(11, 7))

for tracker_name, color in zip(
    ["ByteTrack", "BoT-SORT"],
    COLORS
):

    subset = tracking[
        tracking["tracker"] == tracker_name
    ]

    ax.scatter(
        subset["fps"],
        subset["mota"],
        s=120,
        color=color,
        label=tracker_name
    )

    for _, row in subset.iterrows():

        offset = (
            (8, 8)
            if tracker_name == "BoT-SORT"
            else (8, -15)
        )

        ax.annotate(
            row["model"],
            (row["fps"], row["mota"]),
            xytext=offset,
            textcoords="offset points",
            fontsize=9
        )

ax.set_title(
    "Tracking Accuracy-Speed Trade-off",
    fontsize=16,
    fontweight="bold"
)

ax.set_xlabel("Processing Speed (FPS)")
ax.set_ylabel("MOTA (%)")
ax.legend()
ax.margins(0.18)

fig.tight_layout()

fig.savefig(
    GRAPHS / "accuracy_speed_tradeoff.png",
    dpi=300,
    bbox_inches="tight",
    facecolor="white"
)

plt.close(fig)


# ==========================================
# 8. Print final summary
# ==========================================

print("\n" + "=" * 50)
print("VISION TRACKER - EXPERIMENTAL RESULTS")
print("=" * 50)

print("\nDETECTION RESULTS:")
print(detection.to_string(index=False))

print("\nTRACKING RESULTS:")
print(
    tracking[
        ["model", "tracker", "mota", "idf1", "fps"]
    ].to_string(index=False)
)

print("\nDetection experiments:", len(detection))
print("Tracking experiments:", len(tracking))

print(
    "Total experiments:",
    len(detection) + len(tracking)
)

print(
    "Total graphs:",
    len(list(GRAPHS.glob("*.png")))
)

print("\nResults saved to:", RESULTS)
print("All reports generated successfully!")

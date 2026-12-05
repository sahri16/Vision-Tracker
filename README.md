# Vision Tracker — AI-Based Object Detection and Multi-Object Tracking

## 1. Project Overview

Vision Tracker is an interactive computer vision application designed for object detection and multi-object tracking using images, videos, and live webcam feeds.

The system integrates pretrained YOLO11 models with ByteTrack and BoT-SORT tracking algorithms to detect objects, assign tracking identities, monitor processing performance, and generate downloadable analytical reports.

The project also investigates the trade-off between detection accuracy, tracking performance, and computational efficiency across different model variants and tracking algorithms on CPU-based hardware.

## 2. Project Objectives

- Develop an interactive computer vision application.
- Perform object detection on images and videos.
- Implement multi-object tracking using ByteTrack and BoT-SORT.
- Support live webcam-based object detection and tracking.
- Compare YOLO11n, YOLO11s, and YOLO11m models.
- Evaluate detection and tracking performance using quantitative metrics.
- Investigate accuracy-speed trade-offs on resource-constrained hardware.
- Generate downloadable detection and tracking reports.

## 3. Key Features

- Image-based object detection
- Video-based multi-object tracking
- Live webcam tracking
- Multiple YOLO11 model variants
- ByteTrack and BoT-SORT integration
- Adjustable confidence threshold
- Configurable inference resolution
- Customizable bounding box thickness and label size
- Object counting and class-wise statistics
- Unique tracking ID monitoring
- FPS monitoring
- CSV report generation
- Annotated video export
- Interactive Streamlit dashboard

## 4. Technologies and Tools

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| YOLO11 | Object detection |
| PyTorch | Deep learning framework |
| OpenCV | Image and video processing |
| ByteTrack | Multi-object tracking |
| BoT-SORT | Multi-object tracking |
| Streamlit | Interactive web interface |
| NumPy | Numerical computation |
| Pandas | Data analysis and CSV reporting |
| Motmetrics | Tracking performance evaluation |
| Hugging Face Hub | Selective dataset downloading |
| Pillow | Image processing |

## 5. System Architecture

The system follows a modular computer vision pipeline:

1. Input acquisition from an image, video, or webcam.
2. Image and video frame preprocessing.
3. Object detection using a selected YOLO11 model.
4. Object association using ByteTrack or BoT-SORT for sequential frames.
5. Bounding box visualization and tracking ID assignment.
6. Object counting and performance monitoring.
7. Display of processed results through the Streamlit interface.
8. Export of analytical reports and annotated videos.

## 6. Supported Models

| Model | Parameters | GFLOPs | Characteristics |
|---|---:|---:|---|
| YOLO11n | 2.62M | 6.5 | Lightweight and computationally efficient |
| YOLO11s | 9.44M | 21.6 | Intermediate speed and accuracy |
| YOLO11m | 20.09M | 68.1 | Higher detection performance with greater computational cost |

All three models use pretrained COCO weights supporting 80 object categories. No model training or fine-tuning was performed in this version.

## 7. Project Structure

| File or Directory | Description |
|---|---|
| app.py | Main Streamlit application |
| evaluate.py | Object detection evaluation script |
| evaluate_tracking.py | Multi-object tracking evaluation script |
| download_mot17.py | Selective MOT17 dataset downloader |
| requirements.txt | Python dependencies |
| README.md | Project documentation |
| datasets/ | Local evaluation datasets |
| runs/detect/ | Detection evaluation outputs |
| runs/tracking/ | Tracking evaluation CSV reports |
| yolo11n.pt | Pretrained nano model weights |
| yolo11s.pt | Pretrained small model weights |
| yolo11m.pt | Pretrained medium model weights |

Large datasets, virtual environments, and pretrained weights are intended to remain outside the Git repository.

## 8. Installation and Setup

### Prerequisites

- Python 3.11 recommended
- VS Code or another Python IDE
- Internet connection for initial model and dataset downloads
- Webcam for live tracking functionality

### Windows Setup

Create a virtual environment:

```powershell
py -3.11 -m venv .venv
```

Activate the virtual environment:

```powershell
.venv\Scripts\Activate.ps1
```

Install the required dependencies:

```powershell
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Run the application:

```powershell
.venv\Scripts\python.exe -m streamlit run app.py
```

### Linux and macOS Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open the local Streamlit URL displayed in the terminal.

## 9. Application Usage

1. Select an input source: image, video, or local webcam.
2. Choose a YOLO11 model variant.
3. Select ByteTrack or BoT-SORT for video or webcam tracking.
4. Adjust the confidence threshold and inference resolution.
5. Configure visualization settings.
6. Start object detection or tracking.
7. Review detected objects, tracking identities, class-wise counts, and FPS.
8. Download the available CSV reports and annotated videos.

## 10. Datasets

Three datasets were used for preliminary experimental evaluation.

| Dataset | Evaluation Samples | Purpose |
|---|---:|---|
| COCO8 | 4 validation images, 17 object instances | Initial detection testing |
| COCO128 | 128 images, 929 object instances | Comparative detection evaluation |
| MOT17 | 100 sequential frames | Pedestrian tracking evaluation |

### COCO8

A lightweight dataset used to verify the object detection evaluation pipeline.

### COCO128

A small subset of the COCO training dataset used to compare model performance across a wider range of object categories and scenes.

COCO128 is not an independent held-out test dataset for the pretrained models.

### MOT17

A pedestrian tracking benchmark containing sequential images, bounding box annotations, and object identities.

This project uses the first 100 frames from the MOT17-02-FRCNN ablation sequence, obtained through a Hugging Face dataset mirror.

The complete MOT17 dataset was not required for the preliminary evaluation.

## 11. Experimental Methodology

A total of 12 comparative experiments were conducted:

- Three model evaluations on COCO8.
- Three model evaluations on COCO128.
- Six tracking evaluations using three YOLO11 variants and two tracking algorithms.

### Experimental Environment

| Component | Specification |
|---|---|
| Processor | Intel Core i5-5300U @ 2.30 GHz |
| Computing Device | CPU |
| Operating System | Windows |
| Python | 3.11.9 |
| Ultralytics | 8.4.223 |
| PyTorch | 2.15.0+cpu |
| Inference Size | 640 |
| Tracking Confidence | 0.25 |
| Tracking Frames | 100 |

The tracking experiments used identical input frames, inference resolution, and confidence settings.

## 12. Object Detection Evaluation

### COCO8 Results

| Model | Precision | Recall | mAP50 | mAP50–95 | Inference Time |
|---|---:|---:|---:|---:|---:|
| YOLO11n | 57.0% | 85.0% | 86.1% | 63.7% | 262.0 ms |
| YOLO11s | 93.5% | 78.7% | 94.0% | 75.1% | 963.4 ms |
| YOLO11m | 76.6% | 96.6% | 94.7% | 77.5% | 1959.3 ms |

### COCO128 Results

| Model | Precision | Recall | mAP50 | mAP50–95 | Inference Time |
|---|---:|---:|---:|---:|---:|
| YOLO11n | 66.8% | 59.8% | 67.8% | 51.1% | 209.7 ms |
| YOLO11s | 78.3% | 66.1% | 75.6% | 57.9% | 379.3 ms |
| YOLO11m | 80.9% | 68.7% | 80.0% | 62.5% | 1093.0 ms |

### Detection Processing Speed on COCO128

| Model | Total Processing Time | Estimated FPS |
|---|---:|---:|
| YOLO11n | 217.0 ms | 4.61 |
| YOLO11s | 391.7 ms | 2.55 |
| YOLO11m | 1102.1 ms | 0.91 |

Estimated detection FPS is calculated from preprocessing, inference, and postprocessing times. It excludes tracking and dashboard overhead.

### Detection Evaluation Commands

```powershell
python evaluate.py --model yolo11n.pt --data coco8.yaml
```

COCO128 evaluation:

```powershell
yolo detect val model=yolo11n.pt data=coco128.yaml imgsz=640 batch=1 device=cpu name=yolo11n_coco128
```

```powershell
yolo detect val model=yolo11s.pt data=coco128.yaml imgsz=640 batch=1 device=cpu name=yolo11s_coco128
```

```powershell
yolo detect val model=yolo11m.pt data=coco128.yaml imgsz=640 batch=1 device=cpu name=yolo11m_coco128
```

## 13. Multi-Object Tracking Evaluation

Tracking performance was evaluated using a simplified pedestrian-only MOT17 evaluation pipeline with IoU-based matching at a threshold of 0.5.

### Tracking Results

| Model | Tracker | MOTA | IDF1 | Precision | Recall | FPS |
|---|---|---:|---:|---:|---:|---:|
| YOLO11n | ByteTrack | 13.96% | 31.00% | 76.85% | 20.15% | 3.19 |
| YOLO11n | BoT-SORT | 15.08% | 31.76% | 78.84% | 20.77% | 4.56 |
| YOLO11s | ByteTrack | 14.32% | 32.69% | 73.72% | 22.47% | 3.07 |
| YOLO11s | BoT-SORT | 14.76% | 33.03% | 74.35% | 22.70% | 2.91 |
| YOLO11m | ByteTrack | 17.19% | 37.26% | 74.65% | 26.43% | 1.33 |
| YOLO11m | BoT-SORT | 18.30% | 38.10% | 76.12% | 27.02% | 1.27 |

### Tracking Error Analysis

| Model | Tracker | ID Switches | False Positives | Missed Instances |
|---|---|---:|---:|---:|
| YOLO11n | ByteTrack | 4 | 207 | 2722 |
| YOLO11n | BoT-SORT | 4 | 190 | 2701 |
| YOLO11s | ByteTrack | 5 | 273 | 2643 |
| YOLO11s | BoT-SORT | 4 | 267 | 2635 |
| YOLO11m | ByteTrack | 9 | 306 | 2508 |
| YOLO11m | BoT-SORT | 8 | 289 | 2488 |

### Reproducing Tracking Experiments

Download the required dataset subset:

```powershell
python download_mot17.py
```

Evaluate ByteTrack:

```powershell
python evaluate_tracking.py datasets/MOT17/ablation/MOT17-02-FRCNN --model yolo11n.pt --tracker bytetrack.yaml --max-frames 100
```

Evaluate BoT-SORT:

```powershell
python evaluate_tracking.py datasets/MOT17/ablation/MOT17-02-FRCNN --model yolo11n.pt --tracker botsort.yaml --max-frames 100
```

Repeat the experiments using `yolo11s.pt` and `yolo11m.pt`.

Tracking results are automatically saved as CSV files in `runs/tracking/`.

## 14. Evaluation Metrics

| Metric | Description |
|---|---|
| Precision | Proportion of predicted detections that are correct |
| Recall | Proportion of ground-truth instances successfully detected or matched |
| mAP50 | Mean average precision at an IoU threshold of 0.5 |
| mAP50–95 | Mean average precision across IoU thresholds from 0.5 to 0.95 |
| MOTA | Tracking performance accounting for false positives, misses, and identity switches |
| IDF1 | Measures identity matching performance |
| ID Switches | Number of changes in matched tracking identities |
| False Positives | Incorrect or unmatched predictions |
| Missed Instances | Ground-truth instances not successfully matched |
| FPS | Number of frames processed per second |

## 15. Key Experimental Findings

### Detection Performance

YOLO11m achieved the highest detection performance on COCO128, with an mAP50 of 80.0% and an mAP50–95 of 62.5%.

### Computational Efficiency

YOLO11n demonstrated the lowest inference time of 209.7 milliseconds per image on COCO128, making it a more suitable candidate for resource-constrained environments.

### Tracking Performance

YOLO11m combined with BoT-SORT achieved the highest observed tracking scores, with a MOTA of 18.30% and an IDF1 of 38.10%.

### Tracking Speed

YOLO11n combined with BoT-SORT achieved the highest measured tracking speed of 4.56 FPS in the conducted experiments.

### Tracker Comparison

BoT-SORT achieved higher MOTA and IDF1 scores than ByteTrack across all three evaluated model variants on the selected sequence.

### Accuracy-Speed Trade-off

The experiments demonstrate an observed trade-off between model complexity, detection performance, and processing speed.

Larger models generally achieved higher detection and tracking scores but required greater computational resources.

### Tracking Challenges

Low tracking recall indicates substantial difficulty matching annotated pedestrian instances. Potential contributing factors include crowded scenes, occlusion, small objects, inference resolution, and confidence settings.

These factors require further controlled experiments to establish their individual effects.

## 16. Project Contributions

- Developed a unified computer vision application for image, video, and webcam inputs.
- Integrated multiple pretrained YOLO11 model variants.
- Implemented two multi-object tracking algorithms.
- Developed a configurable tracking evaluation pipeline.
- Implemented selective dataset downloading to reduce storage and bandwidth requirements.
- Conducted 12 comparative detection and tracking experiments.
- Analyzed model performance and computational efficiency on CPU-based hardware.
- Implemented automated CSV report generation and performance monitoring.

The contribution of this project is system integration, implementation, and experimental comparison rather than the development of a novel deep learning architecture.

## 17. Limitations

- The models are pretrained and have not been fine-tuned.
- COCO8 contains only four validation images.
- COCO128 is a subset of COCO training data and does not establish independent generalization performance.
- Tracking evaluation is limited to 100 frames from one sequence.
- The simplified tracking evaluator does not implement official MOT17 distractor and ignore-region preprocessing.
- Tracking scores should not be presented as official MOTChallenge leaderboard results.
- Tracking recall and identity matching performance remain limited.
- CPU-based processing does not achieve smooth real-time frame rates in the reported experiments.
- FPS measurements are based on individual experimental runs and may vary.
- Unique tracking IDs do not necessarily represent unique physical objects.
- Occlusion, lighting conditions, and motion may affect detection and tracking.
- Long videos may require substantial memory.
- Webcam functionality depends on the camera connected to the machine running Streamlit.

## 18. Future Work

- Fine-tune YOLO11 using task-specific datasets.
- Improve small and distant object detection.
- Investigate occlusion-aware tracking.
- Evaluate different confidence thresholds and inference resolutions.
- Perform evaluation on larger independent datasets.
- Implement official MOTChallenge evaluation protocols.
- Conduct repeated performance benchmarks.
- Explore GPU acceleration and model optimization.
- Improve tracking recall and identity consistency.
- Extend the system to traffic monitoring and other computer vision applications.

## 19. References and Resources

- Ultralytics YOLO11: https://docs.ultralytics.com/models/yolo11/
- COCO Dataset: https://cocodataset.org/
- MOT17 Benchmark: https://motchallenge.net/data/MOT17/
- MOT17 Dataset Mirror: https://huggingface.co/datasets/Morrison1025/MOT17
- ByteTrack: https://github.com/ifzhang/ByteTrack
- BoT-SORT: https://github.com/NirAharon/BoT-SORT
- Motmetrics: https://github.com/cheind/py-motmetrics
- Streamlit: https://streamlit.io/
- OpenCV: https://opencv.org/

## 20. Licensing and Acknowledgments

This project uses existing open-source computer vision frameworks, pretrained models, and publicly available datasets.

Users should review the applicable Ultralytics, dataset, and third-party library licenses before redistribution or commercial deployment.

Credit belongs to the original developers and researchers of YOLO11, ByteTrack, BoT-SORT, COCO, and MOTChallenge.

## 21. Author

**Sahrish Anfal**

BS Information Technology  
University of Education, Lahore, Pakistan

Research Interests: Artificial Intelligence, Computer Vision, Machine Learning, and Software Engineering.

---

Developed as an independent computer vision learning and experimental evaluation project.
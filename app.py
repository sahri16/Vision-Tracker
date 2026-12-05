
import streamlit as st
import cv2, tempfile, time
from pathlib import Path
from collections import Counter
import pandas as pd
from ultralytics import YOLO
import numpy as np

st.set_page_config(
    page_title='Vision Tracker',
    layout='wide'
)

st.title('Vision Tracker | Object Detection & Tracking')

# Sidebar settings
mode = st.sidebar.selectbox(
    'Input',
    ['Image', 'Video', 'Local webcam']
)

model_name = st.sidebar.selectbox(
    'Model',
    ['yolo11n.pt', 'yolo11s.pt', 'yolo11m.pt']
)

tracker = st.sidebar.selectbox(
    'Tracker',
    ['bytetrack.yaml', 'botsort.yaml']
)

conf = st.sidebar.slider(
    'Confidence', 0.05, 0.90, 0.15, step=0.05
)

size = st.sidebar.selectbox(
    'Inference size',
    [320, 480, 640, 960, 1280],
    index=2
)

limit = st.sidebar.number_input(
    'Maximum webcam duration (seconds)',
    5, 300, 20
)

# Label settings
font_size = st.sidebar.slider(
    'Label font size', 8, 30, 10
)

line_width = st.sidebar.slider(
    'Bounding box thickness', 1, 5, 1
)

# Convert annotated output to writable NumPy array
def plot_result(result):

    annotated = result.plot(
        line_width=line_width,
        font_size=font_size,
        pil=True
    )

    annotated = np.array(
        annotated,
        dtype=np.uint8,
        copy=True
    )

    return np.ascontiguousarray(annotated)


# File uploader
upload = None if mode == 'Local webcam' else st.file_uploader(
    'Select input',
    type=['jpg', 'jpeg', 'png']
    if mode == 'Image'
    else ['mp4', 'avi', 'mov']
)

if st.button('Run analysis'):

    if mode != 'Local webcam' and upload is None:
        st.error('Upload a file first.')
        st.stop()

    model = YOLO(model_name)

    with tempfile.TemporaryDirectory() as tmp:

        source = 0

        if upload is not None:

            source = str(
                Path(tmp) / ('input' + Path(upload.name).suffix)
            )

            Path(source).write_bytes(upload.getvalue())

        # IMAGE DETECTION
        if mode == 'Image':

            result = model.predict(
                source,
                conf=conf,
                imgsz=size,
                verbose=False
            )[0]

            # Fixed image conversion
            annotated = plot_result(result)

            st.image(
                annotated,
                channels='BGR'
            )

            rows = [
                {
                    'class': model.names[int(c)],
                    'confidence': float(p),
                    'x1': b[0],
                    'y1': b[1],
                    'x2': b[2],
                    'y2': b[3]
                }
                for c, p, b in zip(
                    result.boxes.cls.tolist(),
                    result.boxes.conf.tolist(),
                    result.boxes.xyxy.tolist()
                )
            ]

            df = pd.DataFrame(rows)

            st.dataframe(df)

            st.download_button(
                'Download CSV',
                df.to_csv(index=False),
                'detections.csv'
            )

        # VIDEO AND WEBCAM TRACKING
        else:

            cap = cv2.VideoCapture(source)

            if not cap.isOpened():

                cap.release()

                st.error('Cannot open video or camera')

                st.stop()

            screen = st.empty()
            stats = st.empty()

            rows = []
            seen = {}

            frame_no = 0
            writer = None

            start = time.perf_counter()

            output = str(Path(tmp) / 'tracked.mp4')

            try:

                while (
                    mode != 'Local webcam'
                    or time.perf_counter() - start < limit
                ):

                    ok, frame = cap.read()

                    if not ok:
                        break

                    frame_no += 1

                    # Object detection and tracking
                    result = model.track(
                        frame,
                        persist=True,
                        tracker=tracker,
                        conf=conf,
                        imgsz=size,
                        verbose=False
                    )[0]

                    # Fixed PIL to NumPy conversion
                    annotated = plot_result(result)

                    boxes = result.boxes

                    ids = (
                        boxes.id.int().tolist()
                        if boxes.id is not None
                        else [None] * len(boxes)
                    )

                    current = Counter()

                    for i, c, p, b in zip(
                        ids,
                        boxes.cls.tolist(),
                        boxes.conf.tolist(),
                        boxes.xyxy.tolist()
                    ):

                        name = model.names[int(c)]

                        current[name] += 1

                        if i is not None:
                            seen[i] = name

                        rows.append(
                            dict(
                                frame=frame_no,
                                track_id=i,
                                category=name,
                                confidence=p,
                                x1=b[0],
                                y1=b[1],
                                x2=b[2],
                                y2=b[3]
                            )
                        )

                    # Calculate FPS
                    fps = frame_no / max(
                        time.perf_counter() - start,
                        1e-6
                    )

                    # OpenCV now receives a NumPy array
                    cv2.putText(
                        annotated,
                        f'FPS: {fps:.1f} | IDs: {len(seen)}',
                        (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 0),
                        2
                    )

                    # Save processed video
                    if writer is None:

                        rate = cap.get(cv2.CAP_PROP_FPS)

                        rate = rate if 0 < rate < 120 else 25

                        h, w = annotated.shape[:2]

                        writer = cv2.VideoWriter(
                            output,
                            cv2.VideoWriter_fourcc(*'mp4v'),
                            rate,
                            (w, h)
                        )

                    if writer.isOpened():

                        writer.write(annotated)

                    # Display live output
                    screen.image(
                        annotated,
                        channels='BGR'
                    )

                    stats.write(
                        f'Frame {frame_no} | '
                        f'{fps:.1f} FPS | '
                        f'Current: {dict(current)} | '
                        f'Unique track IDs: {len(seen)}'
                    )

            finally:

                cap.release()

                if writer is not None:
                    writer.release()

            # Final tracking statistics
            st.write(
                'Unique track IDs by last predicted class',
                dict(Counter(seen.values()))
            )

            st.download_button(
                'Download CSV',
                pd.DataFrame(rows).to_csv(index=False),
                'tracks.csv'
            )

            if (
                Path(output).exists()
                and Path(output).stat().st_size > 0
            ):

                st.download_button(
                    'Download annotated video',
                    Path(output).read_bytes(),
                    'tracked.mp4'
                )

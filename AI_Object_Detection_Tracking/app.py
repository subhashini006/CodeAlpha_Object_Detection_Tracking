import streamlit as st
import cv2
from ultralytics import YOLO
import tempfile

st.title("AI Object Detection and Tracking")

# Load YOLO Model
model = YOLO("yolov8n.pt")

# Upload video
uploaded_file = st.file_uploader(
    "Upload a Video",
    type=["mp4", "avi", "mov"]
)

if uploaded_file is not None:

    # Save uploaded video temporarily
    tfile = tempfile.NamedTemporaryFile(delete=False)
    tfile.write(uploaded_file.read())

    cap = cv2.VideoCapture(tfile.name)

    stframe = st.empty()

    while cap.isOpened():

        success, frame = cap.read()

        if not success:
            break

        # Detect objects
        results = model(frame)

        # Draw detections
        annotated_frame = results[0].plot()

        # Convert BGR → RGB
        annotated_frame = cv2.cvtColor(
            annotated_frame,
            cv2.COLOR_BGR2RGB
        )

        stframe.image(
            annotated_frame,
            channels="RGB"
        )

    cap.release()


import cv2
from inference_sdk import InferenceHTTPClient
from inference_sdk.webrtc import WebcamSource, StreamConfig, VideoMetadata

# Initialize client
client = InferenceHTTPClient.init(
    api_url="https://serverless.roboflow.com",
    api_key="pjBsxidkeYrrGNV20d9W"
)

# Configure video source (webcam)
source = WebcamSource(resolution=(1920, 1080))

# Configure streaming options
config = StreamConfig(
    stream_output=["bounding_box_visualization_output"],
    data_output=["predictions"],
    # stream_output=["my_stream_output"], # Uncomment and check your stream output name
    # data_output=["predictions"], # Uncomment and check your data output name
    processing_timeout=1800,             # 30 minutes
    requested_plan="webrtc-gpu-medium",  # Options: webrtc-gpu-small, webrtc-gpu-medium, webrtc-gpu-large
    requested_region="us"                # Options: us, eu, ap
)

# Create streaming session
session = client.webrtc.stream(
    source=source,
    workflow="fire-logic",
    workspace="sshiniganggs-workspace",
    image_input="image",
    config=config
)


# Handle prediction data via datachannel
latest_preds = []

@session.on_data()
def on_data(data: dict, metadata: VideoMetadata):
    global latest_preds
    if not data:
        return
    preds = data.get("predictions", [])
    if isinstance(preds, dict):
        preds = preds.get("predictions", [])
    latest_preds = preds

@session.on_frame
def show_frame(frame, metadata):
    for p in latest_preds:
        x1 = int(p["x"] - p["width"] / 2)
        y1 = int(p["y"] - p["height"] / 2)
        label = f"{p['class']} {p['confidence']:.0%}"
        cv2.putText(frame, label, (x1, max(y1 - 8, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.imshow("Workflow Output", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        session.close()

# Run the session (blocks until closed)
session.run()

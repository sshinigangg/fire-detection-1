
import cv2
from inference_sdk import InferenceHTTPClient
from inference_sdk.webrtc import WebcamSource, StreamConfig, VideoMetadata

# Initialize client
client = InferenceHTTPClient.init(
    api_url="https://serverless.roboflow.com",
    api_key="pjBsxidkeYrrGNV20d9W"
)

# Configure webcam resolution
source = WebcamSource(resolution=(640, 480))

# Configure streaming options
config = StreamConfig(
    stream_output=["label_visualization_output"],
    data_output=["predictions"],
    processing_timeout=3600,
    requested_plan="webrtc-gpu-medium",
    requested_region="ap"
)

# Create streaming session
session = client.webrtc.stream(
    source=source,
    workflow="fire-logic",
    workspace="sshiniganggs-workspace",
    image_input="image",
    config=config
)

# Handle incoming video frames
@session.on_frame
def show_frame(frame, metadata):

    # Display webcam feed with detection annotations
    cv2.imshow("Fire and Smoke Detection", frame)

    # Exit when Q is pressed
    if cv2.waitKey(1) & 0xFF == ord("q"):
        session.close()

# Handle prediction data
@session.on_data()
def on_data(data: dict, metadata: VideoMetadata):
    print(f"Frame {metadata.frame_id}: {data}")

# Run the session
try:
    session.run()

finally:
    cv2.destroyAllWindows()
    print("Detection stopped.")

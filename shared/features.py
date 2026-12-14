import os
import urllib.request
from pathlib import Path
import cv2
import numpy as np
import mediapipe as mp

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
)
MODEL_PATH = Path(__file__).resolve().parent / "pose_landmarker_lite.task"

# Exact MediaPipe landmark indices: shoulders, wrists, hips, knees, ankles
REQUIRED_LANDMARKS = [
    11,  # left_shoulder
    12,  # right_shoulder
    15,  # left_wrist
    16,  # right_wrist
    23,  # left_hip
    24,  # right_hip
    25,  # left_knee
    26,  # right_knee
    27,  # left_ankle
    28,  # right_ankle
]


def _ensure_model() -> str:
    if not MODEL_PATH.exists():
        print("Downloading MediaPipe Pose Landmarker model...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    return str(MODEL_PATH)


def extract_pose_features(image_bgr: np.ndarray, min_visibility: float = 0.5):
    """
    Validates a single-person full-body BGR image and returns:
        (is_valid: bool, features: np.ndarray | None, message: str)
    """
    if image_bgr is None or image_bgr.size == 0:
        return False, None, "Unreadable or empty image input."

    model_path = _ensure_model()
    BaseOptions = mp.tasks.BaseOptions
    PoseLandmarker = mp.tasks.vision.PoseLandmarker
    PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
    VisionRunningMode = mp.tasks.vision.RunningMode

    options = PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        running_mode=VisionRunningMode.IMAGE,
        num_poses=2,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
    )

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)

    with PoseLandmarker.create_from_options(options) as landmarker:
        result = landmarker.detect(mp_image)

    if not result.pose_landmarks:
        return False, None, "No person detected. Ensure your full body is clearly visible."

    if len(result.pose_landmarks) > 1:
        return (
            False,
            None,
            "Multiple people detected. Only one person is supported (use Manual Review if needed).",
        )

    landmarks = result.pose_landmarks[0]

    # Check landmark coverage / visibility for all required joints
    for idx in REQUIRED_LANDMARKS:
        lm = landmarks[idx]
        vis = lm.visibility if lm.visibility is not None else 1.0
        pres = lm.presence if lm.presence is not None else 1.0
        if vis < min_visibility or pres < min_visibility:
            return (
                False,
                None,
                "Critical body joints are missing or occluded (check shoulders, wrists, hips, knees, and ankles).",
            )

    # Normalize coordinates relative to mid-hip center and torso length
    l_shoulder, r_shoulder = landmarks[11], landmarks[12]
    l_hip, r_hip = landmarks[23], landmarks[24]

    hip_cx = (l_hip.x + r_hip.x) / 2.0
    hip_cy = (l_hip.y + r_hip.y) / 2.0
    shoulder_cx = (l_shoulder.x + r_shoulder.x) / 2.0
    shoulder_cy = (l_shoulder.y + r_shoulder.y) / 2.0

    torso_scale = float(np.hypot(shoulder_cx - hip_cx, shoulder_cy - hip_cy))
    if torso_scale < 1e-4:
        return False, None, "Invalid body scale detected. Please retry with a clearer full-body photo."

    coords = []
    for idx in REQUIRED_LANDMARKS:
        lm = landmarks[idx]
        coords.append((lm.x - hip_cx) / torso_scale)
        coords.append((lm.y - hip_cy) / torso_scale)

    features = np.array(coords, dtype=np.float32)
    return True, features, "Valid full-body posture landmarks extracted."

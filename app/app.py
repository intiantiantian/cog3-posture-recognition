import hashlib
import json
import sys
from pathlib import Path

import cv2
import joblib
import numpy as np
import streamlit as st

# Ensure project root is on sys.path so `shared` imports cleanly on Windows
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shared.features import extract_pose_features  # noqa: E402

ARTIFACTS_DIR = ROOT / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "model.joblib"
CONFIG_PATH = ARTIFACTS_DIR / "preprocess_config.json"
LABEL_MAP_PATH = ROOT / "shared" / "label_map.json"

EDUCATIONAL_DESCRIPTIONS = {
    "Neutral standing": (
        "An upright full-body stance with legs straight and arms resting naturally near the sides."
    ),
    "Squat hold": (
        "A lowered stance with hips pushed back and knees bent while both feet remain planted."
    ),
    "Lunge hold": (
        "A split-leg stance with one foot stepped forward and both knees bent to hold a lowered position."
    ),
    "Arms-overhead standing": (
        "An upright standing posture with both arms extended upward above shoulder level."
    ),
}


@st.cache_resource
def load_model_bundle():
    if not MODEL_PATH.exists():
        return None, None, None
    model = joblib.load(MODEL_PATH)
    with open(LABEL_MAP_PATH, "r", encoding="utf-8") as f:
        label_map = json.load(f)
    config = {}
    if CONFIG_PATH.exists():
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            config = json.load(f)
    return model, label_map, config


def decode_uploaded_bytes(raw_bytes: bytes):
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def init_state():
    if "history" not in st.session_state:
        st.session_state["history"] = []
    if "input_reset_key" not in st.session_state:
        st.session_state["input_reset_key"] = 0
    if "last_result" not in st.session_state:
        st.session_state["last_result"] = None


def reset_input():
    st.session_state["input_reset_key"] += 1
    st.session_state["last_result"] = None


def clear_history():
    st.session_state["history"] = []
    st.session_state["last_result"] = None


def main():
    st.set_page_config(page_title="COG3 Posture Recognition", layout="wide")
    init_state()

    st.title("AI Exercise Posture Recognition")
    st.caption(
        "Supported postures: Neutral standing, Squat hold, Lunge hold, and Arms-overhead standing. "
        "Note: Labels visual appearance only—does not provide medical advice, injury diagnosis, or coaching."
    )

    model, label_map, config = load_model_bundle()
    if model is None:
        st.error(
            "Saved model not found at `artifacts/model.joblib`. "
            "Run `python training/train.py` first."
        )
        return

    if config.get("is_dummy_model"):
        st.warning(
            "Currently running with the temporary DUMMY test model. "
            "Collect real photos and run `python training/train.py` before your final demo."
        )

    left_col, right_col = st.columns([1.0, 1.2], gap="large")

    # --- F1: Submit and preview visual input ---
    with left_col:
        st.subheader("1. Submit Full-Body Image")
        input_mode = st.radio(
            "Choose input method:",
            ["Upload Image", "Webcam Snapshot"],
            horizontal=True,
        )

        widget_key = f"visual_input_{st.session_state['input_reset_key']}"
        uploaded_file = None
        if input_mode == "Upload Image":
            uploaded_file = st.file_uploader(
                "Select one full-body front or three-quarter image",
                type=["jpg", "jpeg", "png", "bmp", "webp"],
                key=widget_key,
            )
        else:
            uploaded_file = st.camera_input(
                "Capture a full-body snapshot",
                key=widget_key,
            )

        raw_bytes = None
        file_digest = None
        input_name = None

        if uploaded_file is None:
            st.info("Upload or capture a full-body image above to begin.")
        else:
            raw_bytes = uploaded_file.getvalue()
            file_digest = hashlib.sha256(raw_bytes).hexdigest()[:12]
            input_name = getattr(uploaded_file, "name", "webcam_snapshot.jpg")

            # Clear stale prediction if user switched to a different image
            if (
                st.session_state["last_result"] is not None
                and st.session_state["last_result"].get("digest") != file_digest
            ):
                st.session_state["last_result"] = None

            # Keep preview compact and centered so tall portrait images fit cleanly on screen
            _, img_center, _ = st.columns([1, 4, 1])
            with img_center:
                st.image(
                    raw_bytes,
                    caption=f"Input Preview: {input_name}",
                    width=300,
                )

            col_run, col_retry = st.columns([2, 1])
            with col_run:
                analyze_clicked = st.button("Analyze Posture", type="primary", width="stretch")
            with col_retry:
                st.button("Retry / Clear Input", on_click=reset_input, width="stretch")

            # --- F2, F3, F4: Validate features, run saved model, display educational result ---
            if analyze_clicked:
                image_bgr = decode_uploaded_bytes(raw_bytes)
                is_valid, features, status_msg = extract_pose_features(image_bgr)

                if not is_valid:
                    result_record = {
                        "digest": file_digest,
                        "input_name": input_name,
                        "status": "Invalid Input",
                        "predicted_label": "None",
                        "description": status_msg,
                    }
                else:
                    pred_idx = int(model.predict(features.reshape(1, -1))[0])
                    pred_label = label_map[str(pred_idx)]
                    description = EDUCATIONAL_DESCRIPTIONS[pred_label]
                    result_record = {
                        "digest": file_digest,
                        "input_name": input_name,
                        "status": "Valid",
                        "predicted_label": pred_label,
                        "description": description,
                    }

                st.session_state["last_result"] = result_record
                st.session_state["history"].append(result_record)

    with right_col:
        st.subheader("2. Recognition Result")
        active = st.session_state["last_result"]

        if uploaded_file is None or active is None or active.get("digest") != file_digest:
            st.info("Run posture analysis on an uploaded or captured image to see results here.")
        else:
            if active["status"] == "Valid":
                st.success(
                    f"Status: Valid Input | Predicted Posture: **{active['predicted_label']}**"
                )
                st.write(f"**Description:** {active['description']}")
            elif active["status"] == "Manual Review":
                st.warning(
                    "Status: **Manual Review** — User flagged this readable input as out-of-scope "
                    "(e.g., unsupported posture, multiple people, or occlusion)."
                )
            else:
                st.error(f"Status: Invalid Input — {active['description']}")
                st.caption("Click **Retry / Clear Input** on the left to submit a valid full-body photo.")

            # --- F5: User-initiated Manual Review option ---
            if active["status"] != "Manual Review" and file_digest is not None:
                if st.button("Flag for Manual Review (Out-of-Scope Scene)"):
                    review_record = {
                        "digest": file_digest,
                        "input_name": input_name,
                        "status": "Manual Review",
                        "predicted_label": "Manual Review",
                        "description": (
                            "User-selected review for out-of-scope posture, occlusion, or multiple people."
                        ),
                    }
                    st.session_state["last_result"] = review_record
                    st.session_state["history"].append(review_record)
                    st.rerun()

        # --- F6: Current-session prediction history and Clear History control ---
        st.divider()
        hist_col, clear_col = st.columns([3, 1])
        with hist_col:
            st.subheader("3. Current Session History")
        with clear_col:
            st.button("Clear History", on_click=clear_history, width="stretch")

        history = st.session_state["history"]
        if not history:
            st.caption("No predictions recorded in this session yet.")
        else:
            for idx, item in enumerate(reversed(history), start=1):
                entry_num = len(history) - idx + 1
                st.markdown(
                    f"**#{entry_num}** | `{item['input_name']}` — "
                    f"**{item['predicted_label']}** (*{item['status']}*): {item['description']}"
                )


if __name__ == "__main__":
    main()

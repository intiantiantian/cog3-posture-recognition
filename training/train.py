import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import joblib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from shared.features import REQUIRED_LANDMARKS, extract_pose_features

ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = ROOT / "dataset_raw"
ARTIFACTS_DIR = ROOT / "artifacts"
LABEL_MAP_PATH = ROOT / "shared" / "label_map.json"

CLASS_FOLDERS = {
    0: "0_neutral_standing",
    1: "1_squat_hold",
    2: "2_lunge_hold",
    3: "3_arms_overhead_standing",
}

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_label_map() -> dict:
    with open(LABEL_MAP_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def parse_person_id(image_path: Path) -> str:
    # Expects filenames like squat_p01_01.jpg -> returns "p01"
    parts = image_path.stem.split("_")
    if len(parts) >= 2 and parts[1].strip():
        return parts[1].strip().lower()
    return image_path.stem.lower()


def load_real_dataset(label_map: dict):
    X, y, groups = [], [], []
    skipped = []
    per_class_people = defaultdict(set)

    for class_idx, folder_name in CLASS_FOLDERS.items():
        folder_path = DATASET_DIR / folder_name
        folder_path.mkdir(parents=True, exist_ok=True)

        images = [p for p in sorted(folder_path.iterdir()) if p.suffix.lower() in IMAGE_EXTS]
        for img_path in images:
            img_bgr = cv2.imread(str(img_path))
            ok, features, msg = extract_pose_features(img_bgr)
            if not ok:
                skipped.append((f"{folder_name}/{img_path.name}", msg))
                continue

            person_id = parse_person_id(img_path)
            X.append(features)
            y.append(class_idx)
            groups.append(person_id)
            per_class_people[class_idx].add(person_id)

    print("\n=== DATASET INVENTORY SUMMARY ===")
    for class_idx, folder_name in CLASS_FOLDERS.items():
        count = sum(1 for label in y if label == class_idx)
        n_people = len(per_class_people[class_idx])
        print(
            f"Class {class_idx} ({label_map[str(class_idx)]}): "
            f"{count} usable images | {n_people} independent person IDs"
        )

    if skipped:
        print(f"\nSkipped {len(skipped)} unusable images:")
        for fname, reason in skipped[:10]:
            print(f"  - {fname}: {reason}")

    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int64), np.array(groups)


def generate_dummy_dataset():
    rng = np.random.default_rng(42)
    X, y, groups = [], [], []
    people = ["p01", "p02", "p03", "p04"]

    for class_idx in range(4):
        base_pattern = rng.normal(loc=class_idx * 0.8, scale=0.3, size=20)
        for person in people:
            for _ in range(8):
                sample = base_pattern + rng.normal(0, 0.15, size=20)
                X.append(sample)
                y.append(class_idx)
                groups.append(person)

    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int64), np.array(groups)


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate COG3 posture classifier.")
    parser.add_argument(
        "--dummy",
        action="store_true",
        help="Run with temporary synthetic features to verify pipeline setup.",
    )
    args = parser.parse_args()

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    label_map = load_label_map()

    if args.dummy:
        print("[DUMMY DATA MODE] Generating synthetic features to test pipeline...")
        X, y, groups = generate_dummy_dataset()
    else:
        X, y, groups = load_real_dataset(label_map)

    if len(X) < 8 or len(set(y)) < 4:
        print(
            "\nNot enough usable images across all 4 classes yet.\n"
            f"Place photos inside {DATASET_DIR} subfolders and re-run without --dummy."
        )
        return

    unique_groups = np.unique(groups)
    if len(unique_groups) < 2:
        raise ValueError(
            "Need at least 2 distinct person IDs (e.g., p01 and p02 in filenames) "
            "to create an independent, leak-free test split."
        )

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    train_idx, test_idx = next(splitter.split(X, y, groups))

    X_train, y_train, groups_train = X[train_idx], y[train_idx], groups[train_idx]
    X_test, y_test, groups_test = X[test_idx], y[test_idx], groups[test_idx]

    print("\n=== LEAK-FREE SUBJECT SPLIT ===")
    print(f"Train samples: {len(X_train)} | Train person IDs: {sorted(set(groups_train))}")
    print(f"Test samples:  {len(X_test)} | Test person IDs:  {sorted(set(groups_test))}")

    # Fit scaler and classifier on training data ONLY
    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("classifier", SVC(kernel="rbf", C=10.0, probability=True, random_state=42)),
        ]
    )
    pipeline.fit(X_train, y_train)

    # Evaluate on held-out independent test set
    y_pred = pipeline.predict(X_test)
    acc = float(accuracy_score(y_test, y_pred))
    target_names = [label_map[str(i)] for i in range(4)]

    report_text = classification_report(
        y_test, y_pred, labels=[0, 1, 2, 3], target_names=target_names, zero_division=0
    )
    report_dict = classification_report(
        y_test,
        y_pred,
        labels=[0, 1, 2, 3],
        target_names=target_names,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1, 2, 3])

    print("\n=== HELD-OUT TEST EVALUATION ===")
    print(f"Overall Accuracy: {acc:.4f}")
    print(report_text)

    # Save model and preprocessing metadata
    model_path = ARTIFACTS_DIR / "model.joblib"
    joblib.dump(pipeline, model_path)

    config = {
        "is_dummy_model": args.dummy,
        "required_landmarks": REQUIRED_LANDMARKS,
        "normalization": "mid_hip_centered_torso_scaled",
        "label_map": label_map,
        "train_counts_per_class": {label_map[str(k)]: int(v) for k, v in Counter(y_train).items()},
        "test_counts_per_class": {label_map[str(k)]: int(v) for k, v in Counter(y_test).items()},
        "train_person_ids": sorted(set(groups_train.tolist())),
        "test_person_ids": sorted(set(groups_test.tolist())),
    }
    with open(ARTIFACTS_DIR / "preprocess_config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    with open(ARTIFACTS_DIR / "evaluation_metrics.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "is_dummy_model": args.dummy,
                "overall_accuracy": acc,
                "classification_report": report_dict,
                "confusion_matrix": cm.tolist(),
            },
            f,
            indent=2,
        )

    # Save confusion matrix plot for presentation
    fig, ax = plt.subplots(figsize=(7, 5.5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=target_names)
    disp.plot(ax=ax, cmap="Blues", xticks_rotation=20, colorbar=False)
    title_prefix = "[DUMMY TEST] " if args.dummy else ""
    ax.set_title(f"{title_prefix}Posture Classifier Confusion Matrix (Acc: {acc:.2%})")
    plt.tight_layout()
    cm_path = ARTIFACTS_DIR / "confusion_matrix.png"
    plt.savefig(cm_path, dpi=200)
    plt.close(fig)

    print(f"Saved model to: {model_path}")
    print(f"Saved confusion matrix plot to: {cm_path}")


if __name__ == "__main__":
    main()

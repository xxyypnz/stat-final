from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).parent
DATASET_DIR = ROOT / "dataset"
OUTPUTS_DIR = ROOT / "outputs"

TRAIN_PATH = DATASET_DIR / "training_dataset.csv"
METRICS_PATH = OUTPUTS_DIR / "metrics.json"
OOF_LGB_PATH = OUTPUTS_DIR / "oof_lgb.npy"
OOF_XGB_PATH = OUTPUTS_DIR / "oof_xgb.npy"
OOF_CAT_PATH = OUTPUTS_DIR / "oof_cat.npy"
OOF_Y_PATH = OUTPUTS_DIR / "oof_y.npy"
OUT_CSV_PATH = OUTPUTS_DIR / "train_oof_predictions.csv"

N_CLASSES = 6


def blend(preds_list: list[np.ndarray], weights: np.ndarray) -> np.ndarray:
    blended = sum(w * p for w, p in zip(weights, preds_list))
    blended = blended / blended.sum(axis=1, keepdims=True)
    return blended


def main() -> None:
    train_df = pd.read_csv(TRAIN_PATH, encoding="utf-8", encoding_errors="replace")
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))

    oof_lgb = np.load(OOF_LGB_PATH)
    oof_xgb = np.load(OOF_XGB_PATH)
    oof_cat = np.load(OOF_CAT_PATH)
    oof_y = np.load(OOF_Y_PATH)

    weights = np.array(
        [
            metrics["weights_lgb"],
            metrics["weights_xgb"],
            metrics["weights_cat"],
        ],
        dtype=float,
    )
    oof_blend = blend([oof_lgb, oof_xgb, oof_cat], weights)
    pred_class = oof_blend.argmax(axis=1)
    pred_confidence = oof_blend.max(axis=1)

    id_col = train_df.columns[0]
    label_col = "label"

    if len(train_df) != len(oof_y):
        raise ValueError(
            f"Row count mismatch: training_dataset has {len(train_df)} rows, "
            f"but oof_y has {len(oof_y)} rows."
        )
    if not np.array_equal(train_df[label_col].to_numpy(), oof_y):
        raise ValueError(
            "Label mismatch between training_dataset.csv and outputs/oof_y.npy. "
            "Please confirm these files come from the same run."
        )

    result = pd.DataFrame(
        {
            id_col: train_df[id_col].to_numpy(),
            "label": oof_y,
            "pred_class": pred_class,
            "pred_confidence": pred_confidence,
            "is_correct": (pred_class == oof_y).astype(np.int8),
        }
    )

    for cls in range(N_CLASSES):
        result[f"prob_{cls}"] = oof_blend[:, cls]

    result.to_csv(OUT_CSV_PATH, index=False, encoding="utf-8-sig")

    accuracy = float((pred_class == oof_y).mean())
    class0_ratio = float((pred_class == 0).mean())

    print(f"Saved OOF predictions to: {OUT_CSV_PATH}")
    print(f"Rows: {len(result)}")
    print(f"Accuracy (for quick reference only): {accuracy:.4%}")
    print(f"Predicted class 0 ratio: {class0_ratio:.4%}")
    print("Use prob_0 ~ prob_5 with label for per-row comparison.")


if __name__ == "__main__":
    main()

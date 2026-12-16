"""Evaluate the saved scoring model on the original labeled holdout."""

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import precision_score, recall_score, roc_auc_score

from src.config import FEATURES, TARGET
from src.train import split_data


def evaluate(data_path: Path, model_dir: Path) -> dict:
    data = pd.read_csv(data_path)
    _, _, test, _, _, labels = split_data(data[FEATURES], data[TARGET])
    model = joblib.load(model_dir / "credit_model.pkl")
    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    medians = json.loads((model_dir / "medians.json").read_text(encoding="utf-8"))
    probabilities = model.predict_proba(test.fillna(medians))[:, 1]
    predicted = probabilities >= config["threshold"]
    return {
        "test_size": len(labels),
        "positive_labels": int(labels.sum()),
        "positive_predictions": int(predicted.sum()),
        "threshold": config["threshold"],
        "roc_auc": roc_auc_score(labels, probabilities),
        "precision": precision_score(labels, predicted, zero_division=0),
        "recall": recall_score(labels, predicted, zero_division=0),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/cs-training.csv"))
    parser.add_argument("--models", type=Path, default=Path("models"))
    args = parser.parse_args()
    print(json.dumps(evaluate(args.data, args.models), indent=2))

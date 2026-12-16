# src/train.py
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_recall_curve, roc_auc_score, classification_report
from sklearn.model_selection import train_test_split

from src.config import FEATURES, TARGET


def select_threshold(y_true, y_proba, target_recall: float = 0.5) -> float:
    """Подбирает порог по PR-кривой так, чтобы recall был >= target_recall."""
    precision, recall, thresholds = precision_recall_curve(y_true, y_proba)
    # thresholds на 1 короче precision/recall
    mask = recall[:-1] >= target_recall
    if not mask.any():
        print(f"⚠️ Не удалось достичь recall >= {target_recall}. Берем порог 0.5")
        return 0.5
    
    # Среди порогов, дающих нужный recall, берем тот, где precision максимальный
    best_idx = (precision[:-1] * mask).argmax()
    best_threshold = float(thresholds[best_idx])
    best_precision = float(precision[best_idx])
    best_recall = float(recall[best_idx])
    
    print(f"Выбран порог: {best_threshold:.4f}")
    print(f"  Precision: {best_precision:.4f}, Recall: {best_recall:.4f}")
    return best_threshold

def split_data(X, y):
    """Train 60% / Val 20% / Test 20%. Also used by scripts/evaluate_agents.py to take the holdout."""
    # 1. Делим на Train (60%) и Temp (40%)
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.4, random_state=42, stratify=y
    )
    # 2. Делим Temp на Val (20%) и Test (20%)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def train(data_path: Path, out_dir: Path, target_recall: float = 0.5):
    print(f"Загружаем данные: {data_path}")
    df = pd.read_csv(data_path)
    
    X = df[FEATURES].copy()
    y = df[TARGET].copy()

    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y)

    # ВАЖНО: Считаем медианы ТОЛЬКО на Train!
    medians = X_train.median().to_dict()
    X_train = X_train.fillna(medians)
    X_val = X_val.fillna(medians)
    X_test = X_test.fillna(medians)

    print("Обучаем RandomForest...")
    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=12,
        min_samples_leaf=5,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)

    # Подбираем порог на ВАЛИДАЦИОННОЙ выборке
    proba_val = model.predict_proba(X_val)[:, 1]
    threshold = select_threshold(y_val, proba_val, target_recall)

    # Оцениваем на ТЕСТОВОЙ выборке
    proba_test = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, proba_test)
    print(f"Честный ROC-AUC на тесте: {auc:.4f}")

    # Сохраняем артефакты
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. Модель
    model_path = out_dir / "credit_model.pkl"
    joblib.dump(model, model_path, compress=3)
    print(f"Модель сохранена: {model_path}")
    
    # 2. Медианы (для заполнения пропусков при скоринге)
    medians_path = out_dir / "medians.json"
    with open(medians_path, "w", encoding="utf-8") as f:
        json.dump(medians, f, ensure_ascii=False, indent=2)
    print(f"Медианы сохранены: {medians_path}")
    
    # 3. Конфиг (порог и список признаков)
    config = {
        "threshold": threshold,
        "features": FEATURES,
        "target_recall": target_recall,
        "roc_auc": round(float(auc), 4),
        "model_version": "1.0"
    }
    config_path = out_dir / "config.json"
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)
    print(f"Конфиг сохранен: {config_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True, help="Путь к cs-training.csv")
    parser.add_argument("--out", type=Path, default=Path("models"), help="Куда сохранять артефакты")
    parser.add_argument("--target-recall", type=float, default=0.5, help="Целевой recall")
    args = parser.parse_args()

    train(args.data, args.out, args.target_recall)
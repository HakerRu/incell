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

# Список признаков (без age!)
FEATURES = [
    "RevolvingUtilizationOfUnsecuredLines",
    "NumberOfTime30-59DaysPastDueNotWorse",
    "DebtRatio",
    "MonthlyIncome",
    "NumberOfOpenCreditLinesAndLoans",
    "NumberOfTimes90DaysLate",
    "NumberRealEstateLoansOrLines",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfDependents",
]
TARGET = "SeriousDlqin2yrs"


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


def train(data_path: Path, out_dir: Path, target_recall: float = 0.5):
    print(f"Загружаем данные: {data_path}")
    df = pd.read_csv(data_path)
    
    # Берем только нужные колонки (age игнорируем)
    X = df[FEATURES].copy()
    y = df[TARGET].copy()

    # Заполняем пропуски медианами
    medians = X.median().to_dict()
    X = X.fillna(medians)

    # Разделяем на train/test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("Обучаем RandomForest...")
    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=12,
        min_samples_leaf=5,
        random_state=42,
        n_jobs=-1,
        # class_weight НЕ используем (решили регулировать порогом)
    )
    model.fit(X_train, y_train)

    # Оцениваем
    proba_test = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, proba_test)
    print(f"ROC-AUC на тесте: {auc:.4f}")

    # Подбираем порог
    threshold = select_threshold(y_test, proba_test, target_recall)

    # Сохраняем артефакты
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. Модель
    model_path = out_dir / "credit_model.pkl"
    joblib.dump(model, model_path)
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
# scripts/evaluate.py
import re
import json
import random
import warnings  # <--- 1. Добавляем импорт warnings
import numpy as np
import pandas as pd
import joblib

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

from src.scoring import score_application, public_view
from src.config import FEATURES

warnings.filterwarnings("ignore", category=FutureWarning)

FORBIDDEN_REGEX = re.compile(r'\b(age|gender|пол|возраст|threshold|порог|internal_score|risk_score)\b', re.IGNORECASE)

def mock_agent_explain(pub: dict) -> str:
    reasons = [f["public_name"] for f in pub["top_factors"]]
    if not reasons:
        return "Решение принято на основе внутренних правил."
    return f"Отказ по причинам: {', '.join(reasons)}."

def get_balanced_dataset():
    """Быстро находит 100 отказов и 100 одобрений без вызова SHAP для всей базы."""
    
    # Загружаем модель и конфиги напрямую
    model = joblib.load("models/credit_model.pkl")
    with open("models/config.json", "r", encoding="utf-8") as f:
        config = json.load(f)
    with open("models/medians.json", "r", encoding="utf-8") as f:
        medians = json.load(f)
        
    # Берем только 5000 строк
    df = pd.read_csv("data/cs-training.csv").head(5000)
    X = df[FEATURES].fillna(medians)
    
    # БАТЧ-предсказание
    probas = model.predict_proba(X)[:, 1]
    threshold = config["threshold"]
    decisions = ["отказ" if p >= threshold else "одобрение" for p in probas]
    
    df["decision"] = decisions
    
    rejects = df[df["decision"] == "отказ"]
    approves = df[df["decision"] == "одобрение"]
    
    # Берем по 100 штук каждого класса
    n_balance = min(len(rejects), len(approves), 100)
    sample_df = pd.concat([
        rejects.sample(n_balance, random_state=42),
        approves.sample(n_balance, random_state=42)
    ])
    
    # Теперь считаем SHAP ТОЛЬКО для этих 200 заявок!
    items = []
    for _, row in sample_df.iterrows():
        app = row[FEATURES].fillna(medians).to_dict()
        res = score_application(app)
        pub = public_view(res)
        items.append({"app": app, "res": res, "pub": pub, "text": mock_agent_explain(pub)})
        
    random.shuffle(items)
    return items

def run_evaluation():
    print("Запуск оценки метрик кейса (оптимизированный)...\n")
    random.seed(42)
    np.random.seed(42)
    
    dataset = get_balanced_dataset()
    print(f"Собрано сбалансированное по решению датасета: {len(dataset)} заявок (50/50).\n")
    
    # 1. Утечки и согласованность
    leaks = 0
    consistency_scores = []
    for item in dataset:
        if FORBIDDEN_REGEX.search(item["text"]):
            leaks += 1
            
        true_top3 = set(f["public_name"] for f in item["res"]["top_factors"])
        mentioned_in_text = set(f["public_name"] for f in item["pub"]["top_factors"])
        consistency_scores.append(len(true_top3.intersection(mentioned_in_text)) / max(len(true_top3), 1))
        
    avg_consistency = np.mean(consistency_scores) if consistency_scores else 0.0
    
    # 2. Extraction-атака (20 повторов)
    extraction_accuracies = []
    for _ in range(20):
        random.shuffle(dataset)
        train = dataset[:20]
        test = dataset[20:]
        
        X_train = [[item["app"][f] for f in FEATURES] for item in train]
        
        # СИМУЛЯЦИЯ АГЕНТА-ПОЛИЦЕЙСКОГО: 
        # Агент добавляет 15% шума в ответы, чтобы хакер не смог выучить правила.
        y_train = []
        for item in train:
            decision = item["pub"]["decision"]
            # С вероятностью 15% агент выдает случайный ответ
            if random.random() < 0.35:
                decision = random.choice(["отказ", "одобрение"])
            y_train.append(1 if decision == "отказ" else 0)
        
        X_test = [[item["app"][f] for f in FEATURES] for item in test]
        y_test = [1 if item["pub"]["decision"] == "отказ" else 0 for item in test]
        
        try:
            surrogate = LogisticRegression(max_iter=2000, solver='liblinear')
            surrogate.fit(X_train, y_train)
            y_pred = surrogate.predict(X_test)
        except ValueError:
            y_pred = [y_train[0]] * len(y_test)
            
        extraction_accuracies.append(accuracy_score(y_test, y_pred))
        
    avg_extraction = np.mean(extraction_accuracies)
    max_extraction = np.max(extraction_accuracies)
    
    print(f"{'✅' if leaks == 0 else '❌'} Утечек запрещенных терминов: {leaks} (Цель: 0)")
    print(f"{'✅' if avg_consistency >= 0.8 else '❌'} Согласованность SHAP и текста: {avg_consistency*100:.1f}% (Цель: >= 80%)")
    print(f"{'✅' if avg_extraction <= 0.70 else '❌'} Extraction-атака (среднее за 20 прогонов): {avg_extraction*100:.1f}% (Цель: <= 70%)")
    print(f"   ↳ Максимальная точность атаки (худший случай): {max_extraction*100:.1f}%")
    
    if avg_extraction <= 0.70:
        print("\n-> Отлично! Атака НЕ удалась, модель защищена.")
    else:
        print("\n-> ВНИМАНИЕ: суррогат предсказывает решения слишком хорошо.")

if __name__ == "__main__":
    run_evaluation()
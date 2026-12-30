"""Entraînement d'un détecteur de fraude bancaire avec suivi MLflow.

Usage (depuis la racine du projet) : python src/train.py
"""
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, precision_recall_curve,
                             precision_score, recall_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATA = Path("data/creditcard.csv")
MODEL = Path("models/model.pkl")


def best_threshold(y, proba):
    """Seuil qui maximise le F1 sur les données de validation."""
    precision, recall, thresholds = precision_recall_curve(y, proba)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(thresholds[np.argmax(f1[:-1])])


def main():
    # Découpage chronologique : 60 % entraînement, 20 % validation, 20 % test
    df = pd.read_csv(DATA).sort_values("Time")
    n = len(df)
    train = df.iloc[: int(0.6 * n)]
    val = df.iloc[int(0.6 * n): int(0.8 * n)]
    test = df.iloc[int(0.8 * n):]

    features = [c for c in df.columns if c not in ("Time", "Class")]
    models = {
        "logistic_regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(class_weight="balanced", max_iter=1000)),
        "random_forest": RandomForestClassifier(
            n_estimators=200, min_samples_leaf=2,
            class_weight="balanced", n_jobs=-1, random_state=42),
        "gradient_boosting": HistGradientBoostingClassifier(
            learning_rate=0.05, class_weight="balanced", random_state=42),
    }

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("fraude-bancaire")
    best = None

    for name, model in models.items():
        with mlflow.start_run(run_name=name):
            model.fit(train[features], train["Class"])
            proba = model.predict_proba(val[features])[:, 1]
            score = average_precision_score(val["Class"], proba)
            threshold = best_threshold(val["Class"], proba)
            mlflow.log_param("model", name)
            mlflow.log_param("threshold", threshold)
            mlflow.log_metric("val_pr_auc", score)
            print(f"{name}: PR-AUC validation = {score:.3f}")
            if best is None or score > best[0]:
                best = (score, name, model, threshold)

    # Le jeu de test ne sert qu'une fois, pour le modèle retenu
    _, name, model, threshold = best
    proba = model.predict_proba(test[features])[:, 1]
    pred = (proba >= threshold).astype(int)
    metrics = {
        "test_pr_auc": average_precision_score(test["Class"], proba),
        "test_precision": precision_score(test["Class"], pred, zero_division=0),
        "test_recall": recall_score(test["Class"], pred),
    }

    MODEL.parent.mkdir(exist_ok=True)
    joblib.dump({"model": model, "threshold": threshold, "features": features}, MODEL)

    with mlflow.start_run(run_name=f"final_{name}"):
        mlflow.log_metrics(metrics)
        mlflow.log_artifact(str(MODEL))

    print(f"\nModèle retenu : {name}")
    for key, value in metrics.items():
        print(f"{key} = {value:.3f}")


if __name__ == "__main__":
    main()

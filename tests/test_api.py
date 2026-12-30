"""Teste l'API avec un petit modèle factice (sans les données réelles)."""
import importlib

import joblib
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression


@pytest.fixture
def client(tmp_path, monkeypatch):
    X = pd.DataFrame({"V1": [0.0, 0.1, 3.0, 3.1], "Amount": [10.0, 12.0, 500.0, 600.0]})
    model = LogisticRegression().fit(X, [0, 0, 1, 1])
    path = tmp_path / "model.pkl"
    joblib.dump({"model": model, "threshold": 0.5, "features": list(X.columns)}, path)
    monkeypatch.setenv("MODEL_PATH", str(path))
    monkeypatch.setenv("LOG_PATH", str(tmp_path / "predictions.csv"))
    import api.main
    return TestClient(importlib.reload(api.main).app)


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_predict(client):
    body = client.post("/predict", json={"V1": 3.0, "Amount": 550}).json()
    assert 0 <= body["probability"] <= 1
    assert isinstance(body["fraud"], bool)


def test_champ_manquant(client):
    assert client.post("/predict", json={"V1": 1.0}).status_code == 422

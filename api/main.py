"""API de détection de fraude."""
import csv
import logging
import os
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import create_model

bundle = joblib.load(os.getenv("MODEL_PATH", "models/model.pkl"))
LOG = Path(os.getenv("LOG_PATH", "logs/predictions.csv"))
FEATURES = bundle["features"]

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("fraude")

# Un champ numérique obligatoire par variable du modèle
Transaction = create_model("Transaction", **{name: (float, ...) for name in FEATURES})

app = FastAPI(title="Détection de fraude bancaire")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(transaction: Transaction):
    row = transaction.model_dump()
    proba = float(bundle["model"].predict_proba(pd.DataFrame([row])[FEATURES])[0, 1])
    fraud = proba >= bundle["threshold"]

    LOG.parent.mkdir(parents=True, exist_ok=True)
    new_file = not LOG.exists()
    with LOG.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["date", *FEATURES, "probability", "fraud"])
        if new_file:
            writer.writeheader()
        writer.writerow({"date": datetime.now(timezone.utc).isoformat(),
                         **row, "probability": proba, "fraud": int(fraud)})
    logger.info("prediction probability=%.4f fraud=%s", proba, fraud)

    return {"probability": proba, "fraud": bool(fraud)}

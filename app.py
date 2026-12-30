"""Démo et API de détection de fraude sur Hugging Face Spaces (Gradio)."""
import json

import gradio as gr
import joblib
import pandas as pd
import spaces

bundle = joblib.load("models/model.pkl")
FEATURES = bundle["features"]


@spaces.GPU
def gpu_inutilise():
    """ZeroGPU exige une fonction décorée ; le modèle tourne sur CPU."""


def predict(transaction: str):
    try:
        data = json.loads(transaction)
        row = pd.DataFrame([{name: float(data[name]) for name in FEATURES}])
    except (ValueError, KeyError, TypeError):
        raise gr.Error("JSON invalide : les variables V1 à V28 et Amount sont obligatoires.")
    proba = float(bundle["model"].predict_proba(row)[0, 1])
    return {"probability": proba, "fraud": proba >= bundle["threshold"]}


demo = gr.Interface(
    fn=predict,
    inputs=gr.Textbox(label="Transaction (JSON)", lines=8,
                      value=json.dumps({name: 0.0 for name in FEATURES})),
    outputs=gr.JSON(label="Résultat"),
    title="Détection de fraude bancaire",
    api_name="predict",
)
demo.launch()
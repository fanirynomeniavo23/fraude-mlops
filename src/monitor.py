"""Rapport de dérive des données avec Evidently."""
from pathlib import Path

import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset

df = pd.read_csv("data/creditcard.csv").sort_values("Time")
features = [c for c in df.columns if c not in ("Time", "Class")]
reference = df.iloc[: int(0.6 * len(df))][features]

log = Path("logs/predictions.csv")
if log.exists():
    current = pd.read_csv(log)[features]
    source = "journal de l'API"
else:
    current = df.iloc[int(0.8 * len(df)):][features]
    source = "dernière partie du jeu de données"

snapshot = Report([DataDriftPreset()]).run(
    current_data=current, reference_data=reference)
Path("reports").mkdir(exist_ok=True)
snapshot.save_html("reports/drift.html")
print(f"Rapport créé : reports/drift.html (source : {source})")

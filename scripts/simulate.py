"""Envoie des transactions récentes à l'API locale."""
import json
import urllib.request

import pandas as pd

df = pd.read_csv("data/creditcard.csv").sort_values("Time")
sample = df.iloc[int(0.8 * len(df)):].sample(200, random_state=1)
alerts = 0
for row in sample.drop(columns=["Time", "Class"]).to_dict("records"):
    request = urllib.request.Request(
        "http://localhost:8000/predict", data=json.dumps(row).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request) as response:
        alerts += json.load(response)["fraud"]
print(f"200 transactions envoyées, {alerts} alertes")

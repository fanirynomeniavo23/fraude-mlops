"""Crée une page web autonome (Space Static) à partir du modèle entraîné.

Usage, à la racine du projet : python export_static.py
"""
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import average_precision_score, precision_score, recall_score

bundle = joblib.load("models/model.pkl")
scaler, clf = [step for _, step in bundle["model"].steps]
features = bundle["features"]

df = pd.read_csv("data/creditcard.csv").sort_values("Time")
recent = df.iloc[int(0.8 * len(df)):]


def proba(frame):
    return bundle["model"].predict_proba(frame[features])[:, 1]


fraudes = recent[recent.Class == 1]
normales = recent[recent.Class == 0]
p = proba(recent)
alerte = p >= bundle["threshold"]

data = {
    "scores": {
        "Fraudes détectées": f"{recall_score(recent.Class, alerte):.0%}",
        "Alertes justes": f"{precision_score(recent.Class, alerte, zero_division=0):.0%}",
        "PR-AUC": f"{average_precision_score(recent.Class, p):.2f}",
    },
    "features": features,
    "mean": scaler.mean_.tolist(),
    "scale": scaler.scale_.tolist(),
    "coef": clf.coef_[0].tolist(),
    "intercept": float(clf.intercept_[0]),
    "threshold": bundle["threshold"],
    "fraude": fraudes.iloc[proba(fraudes).argmax()][features].to_dict(),
    "normale": normales.iloc[proba(normales).argmin()][features].to_dict(),
}

PAGE = """<!doctype html>
<html lang="fr">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Détection de fraude bancaire</title>
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;600&display=swap" rel="stylesheet">
<style>
:root{color-scheme:light dark;--bg:#eef2f6;--panel:#fff;--ink:#14273f;--soft:#56687f;--line:#c9d3df;--main:#1f5fa8;--ok:#197a52;--bad:#b3263b}
@media (prefers-color-scheme:dark){:root{--bg:#0f1a29;--panel:#172538;--ink:#e8eef6;--soft:#a3b3c7;--line:#31445e;--main:#6ea8ee;--ok:#55c794;--bad:#ff7a8a}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.5 "IBM Plex Sans",system-ui,sans-serif}
main{max-width:44rem;margin:auto;padding:2rem 1rem}
h1{margin:0 0 .3rem;font-size:1.8rem}
p{color:var(--soft);margin:.3rem 0 1rem}
section{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:1.2rem;margin:1rem 0}
button,input,textarea{font:inherit;color:inherit;border:1px solid var(--line);border-radius:6px;background:var(--panel)}
button{padding:.55rem 1rem;cursor:pointer}
button[aria-pressed=true]{border-color:var(--main);box-shadow:inset 0 0 0 1px var(--main)}
#run{width:100%;margin-top:1rem;background:var(--main);color:var(--panel);border-color:var(--main);font-weight:600}
label{display:block;margin-top:1rem}
input,textarea{width:100%;padding:.5rem}
textarea{height:12rem;font-size:.85rem}
summary{cursor:pointer;margin-top:1rem;color:var(--soft)}
#verdict{font-size:1.6rem;font-weight:600;margin:0;color:var(--ink)}
.bar{position:relative;height:14px;border:1px solid var(--line);border-radius:7px;margin:.8rem 0}
#fill{height:100%;width:0;border-radius:7px}
#mark{position:absolute;top:-5px;bottom:-5px;width:2px;background:var(--ink)}
dl{display:flex;flex-wrap:wrap;gap:2rem;margin:0}
dd{margin:0;font-size:1.4rem;font-weight:600}
dt{color:var(--soft)}
</style>
</head>
<body>
<main>
<h1>Détection de fraude bancaire</h1>
<p>Choisissez une transaction, puis analysez-la. Le modèle (régression logistique) s’exécute dans votre navigateur.</p>
<section>
<button id="normale">Transaction normale</button>
<button id="fraude">Transaction frauduleuse</button>
<label for="amount">Montant de la transaction</label>
<input id="amount" type="number" step="0.01" min="0">
<details><summary>Voir toutes les variables (V1 à V28 anonymisées)</summary>
<textarea id="input" aria-label="Variables au format JSON"></textarea></details>
<button id="run">Analyser la transaction</button>
</section>
<section aria-live="polite">
<p id="verdict">En attente d’analyse</p>
<div class="bar"><div id="fill"></div><div id="mark"></div></div>
<p id="detail">Le trait indique le seuil d’alerte.</p>
</section>
<section>
<p>Performance mesurée sur les transactions les plus récentes, non utilisées à l’entraînement</p>
<dl id="scores"></dl>
</section>
</main>
<script>
const M = __DATA__;
const $ = id => document.getElementById(id);
const pct = v => (100 * v).toLocaleString("fr-FR", {maximumFractionDigits: 1}) + " %";
function reset() {
  $("verdict").textContent = "En attente d’analyse";
  $("verdict").style.color = "";
  $("fill").style.width = "0";
  $("detail").textContent = "Le trait indique le seuil d’alerte.";
}
for (const name of ["normale", "fraude"]) {
  $(name).onclick = () => {
    $("input").value = JSON.stringify(M[name], null, 1);
    $("amount").value = M[name].Amount;
    for (const n of ["normale", "fraude"]) $(n).setAttribute("aria-pressed", n === name);
    reset();
  };
}
$("run").onclick = () => {
  try {
    const t = JSON.parse($("input").value);
    t.Amount = $("amount").valueAsNumber;
    let z = M.intercept;
    M.features.forEach((f, i) => {
      if (!Number.isFinite(t[f])) throw new Error(f);
      z += M.coef[i] * (t[f] - M.mean[i]) / M.scale[i];
    });
    const p = 1 / (1 + Math.exp(-z));
    const bad = p >= M.threshold;
    const color = bad ? "var(--bad)" : "var(--ok)";
    $("verdict").textContent = bad ? "Fraude suspectée" : "Transaction normale";
    $("verdict").style.color = color;
    $("fill").style.background = color;
    $("fill").style.width = 100 * p + "%";
    $("detail").textContent = "Probabilité de fraude : " + pct(p) + ". Seuil d’alerte : " + pct(M.threshold) + ".";
  } catch (e) {
    reset();
    $("verdict").textContent = "Vérifiez le montant et les variables";
  }
};
$("mark").style.left = 100 * M.threshold + "%";
for (const [label, value] of Object.entries(M.scores))
  $("scores").insertAdjacentHTML("beforeend", "<div><dt>" + label + "</dt><dd>" + value + "</dd></div>");
$("normale").click();
</script>
</body>
</html>
"""

out = Path("space_static")
out.mkdir(exist_ok=True)
(out / "index.html").write_text(PAGE.replace("__DATA__", json.dumps(data)), encoding="utf-8")
print("Page créée : space_static/index.html")
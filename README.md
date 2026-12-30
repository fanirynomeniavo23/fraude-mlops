# Détection de fraude bancaire (MLOps)

Données : « Credit Card Fraud Detection » (Kaggle), à placer dans `data/creditcard.csv`.
Python 3.12 recommandé. Toutes les commandes se lancent depuis la racine du projet.

## 1. Installation
    python -m venv .venv
    source .venv/bin/activate        # Windows : .venv\Scripts\activate
    pip install -r requirements-dev.txt

## 2. Données et entraînement
    git init -b main
    dvc init
    dvc add data/creditcard.csv
    python src/train.py
    mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000

## 3. API et tests
    python -m pytest
    uvicorn api.main:app --reload
Documentation interactive : http://localhost:8000/docs
Dans un second terminal : `python scripts/simulate.py`

## 4. Docker
    docker build -t fraude-api .
    docker run -p 8000:8000 fraude-api

## 5. Monitoring
    python src/monitor.py
Ouvrir `reports/drift.html`. Le rapport mesure la dérive des données, pas la performance du modèle
(il faudrait pour cela connaître les vraies fraudes après coup).
Si les données ou les résultats se dégradent : mettre à jour les données et relancer `src/train.py`.

## 6. CI/CD et déploiement AWS
Les tests tournent à chaque push sur `main`. `models/model.pkl` doit être ajouté au dépôt Git.

Pour activer le déploiement :
1. Créer dans AWS le dépôt ECR `fraude-api`, le cluster `fraude-cluster`, le groupe de logs
   `/ecs/fraude-api`, le rôle `ecsTaskExecutionRole` et le service Fargate `fraude-service`.
2. Remplacer `ACCOUNT_ID` et `REGION` dans `aws/task-definition.json`.
3. Dans GitHub : secrets `AWS_ACCESS_KEY_ID` et `AWS_SECRET_ACCESS_KEY`,
   variables `AWS_REGION` et `AWS_DEPLOY=true`.

Attention : AWS est facturé, et l'API n'a pas d'authentification. Limiter l'accès réseau
et supprimer les ressources après la démonstration.
Infrastructure (CPU, mémoire, logs) : CloudWatch. Le journal `logs/predictions.csv`
d'un conteneur ECS est perdu à son remplacement.

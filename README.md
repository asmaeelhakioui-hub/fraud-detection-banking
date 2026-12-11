# Détection de fraude bancaire sensible aux coûts et explicable

Système de bout en bout qui note chaque transaction par carte, déclenche une alerte selon un seuil réglé sur le **coût métier**, et **explique** chaque alerte avec SHAP. Le modèle est servi par une API FastAPI, suivi dans un tableau de bord Streamlit et testé en continu par GitHub Actions.

![Tableau de bord de l'analyste fraude](reports/figures/dashboard.png)

## Résultats

Évaluation sur la **période de test** : les 20 % de transactions les plus récentes, jamais vues pendant l'entraînement ni pendant les choix de modèle et de seuil. Elle contient 56 962 transactions, dont 75 fraudes pour 7 729 €.

| Indicateur (XGBoost, seuil 0,834) | Valeur |
|---|---|
| Fraudes détectées | **57 / 75** (rappel 76 %) |
| Alertes justes | **89 %** (7 fausses alertes sur 56 887 transactions normales) |
| Montant de fraude bloqué | 5 091 € sur 7 729 € |
| Économie nette vs sans modèle | **4 771 € (62 %)**, coût des vérifications déduit |
| PR-AUC / ROC-AUC | 0,803 / 0,979 |
| Latence de l'API avec explication SHAP | environ 13 ms par transaction |

### Comparaison des modèles

| Modèle | Type | PR-AUC val | PR-AUC test | ROC-AUC test | Précision | Rappel | Alertes | Économie |
|---|---|---|---|---|---|---|---|---|
| **XGBoost** | supervisé | **0.778** | **0.803** | 0.979 | 89 % | 76 % | 64 | 62 % |
| Régression logistique | supervisé | 0.757 | 0.778 | 0.982 | 96 % | 67 % | 52 | 58 % |
| LightGBM | supervisé | 0.709 | 0.728 | 0.882 | 86 % | 75 % | 65 | 65 % |
| Autoencodeur | non supervisé | 0.067 | 0.149 | 0.963 | 19 % | 65 % | 264 | 44 % |
| Isolation Forest | non supervisé | 0.022 | 0.042 | 0.953 | 4 % | 63 % | 1 125 | −14 % |

Ce qu'il faut retenir :
- **La ROC-AUC trompe** sur des données aussi déséquilibrées (0,17 % de fraudes). L'Isolation Forest affiche 0,95 de ROC-AUC mais déclenche 1 125 alertes pour 47 fraudes : il coûte plus cher que de ne rien faire. C'est pourquoi le choix du modèle se fait sur la **PR-AUC**.
- **Les méthodes non supervisées** détectent des anomalies, pas des fraudes. Elles servent de filet de sécurité quand les étiquettes manquent, mais un modèle supervisé est nettement meilleur quand on en a.
- **La régression logistique** reste un concurrent sérieux : elle est très précise et facile à expliquer à un régulateur.

![Courbes précision-rappel](reports/figures/pr_curves.png)

## Le coût métier au centre

Un modèle de fraude ne se juge pas à son exactitude : en prédisant « normal » partout, on obtient 99,8 % d'exactitude et on perd toutes les fraudes. On modélise donc ce que coûte chaque décision :

| Situation | Coût pour la banque |
|---|---|
| Fraude non détectée | le montant de la transaction |
| Alerte (vraie ou fausse) | une vérification : 5 € par défaut (temps d'analyste, gêne client) |
| Transaction normale autorisée | 0 |

Le seuil retenu est celui qui **minimise le coût total sur la validation**. La courbe ci-dessous montre le coût sur la période de test : il existe un large plateau de seuils rentables entre environ 0,05 et 0,9. En dessous, les fausses alertes font exploser le coût.

![Coût selon le seuil](reports/figures/cost_curve.png)

Dans le tableau de bord, on peut changer le coût d'une vérification et voir le seuil optimal, les alertes et l'économie se recalculer.

## Explicabilité

Chaque alerte renvoyée par l'API est accompagnée des 5 variables qui ont le plus pesé dans la décision (valeurs SHAP). Au niveau global, V14, V4, V12 et V10 dominent, et un montant élevé pousse légèrement vers la fraude.

![Importance SHAP](reports/figures/shap_summary.png)

## Architecture

```
creditcard.csv ──► fraud.train ──► models/model.joblib + metadata.json (seuil)
                       │                    │
                       ▼                    ▼
           reports/ (métriques, figures)   api/main.py (FastAPI)  ◄── scripts/stream_simulator.py
                       │                    │                         (flux de paiements)
                       └────────► app/dashboard.py (Streamlit, analyste fraude)
```

```
├── src/fraud/
│   ├── config.py        chemins et hypothèses de coût
│   ├── features.py      variables : log(montant), heure cyclique, V1..V28
│   ├── cost.py          coût d'un seuil, recherche du seuil optimal
│   ├── train.py         découpage temporel, 5 modèles, choix, figures
│   └── predictor.py     notation et explication SHAP (utilisé par l'API et le dashboard)
├── api/main.py          /health, /predict, /predict/batch
├── app/dashboard.py     tableau de bord de l'analyste
├── scripts/stream_simulator.py   rejoue la période de test comme un flux temps réel
├── tests/               9 tests (variables, coût, API sur un modèle synthétique)
├── Dockerfile, docker-compose.yml
└── .github/workflows/ci.yml      tests + build Docker à chaque push
```

## Choix méthodologiques

- **Découpage temporel 60/20/20** et non aléatoire : on entraîne sur le passé et on évalue sur le futur, comme en production. Un découpage aléatoire laisserait fuiter des informations du futur.
- **Aucune décision n'utilise le test.** Le modèle est choisi sur la PR-AUC de validation, le seuil sur le coût de validation.
- **Déséquilibre des classes** : pondération de la classe fraude par √(normales/fraudes) plutôt que du sur-échantillonnage, ce qui évite de créer des fraudes artificielles.
- **Variables** : le montant est passé au logarithme, l'heure est encodée en sinus et cosinus pour que 23 h soit proche de minuit.

## Lancer le projet

1. Télécharger `creditcard.csv` depuis [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) dans `data/`.
2. Lancer :

```bash
pip install -r requirements.txt
make train        # entraîne les 5 modèles (environ 30 s), écrit models/ et reports/
make test         # 9 tests
make api          # http://localhost:8000/docs
make dashboard    # http://localhost:8501
make stream       # dans un autre terminal, avec l'API lancée : flux de paiements en direct
```

Avec Docker, le modèle entraîné est déjà dans le dépôt :

```bash
docker compose up --build    # API sur :8000, dashboard sur :8501
```

Exemple d'appel :

```bash
curl -X POST "http://localhost:8000/predict" -H "Content-Type: application/json" \
     -d '{"Time": 406, "V1": -2.31, "V2": 1.95, ..., "V28": -0.14, "Amount": 0.0}'
```

Exemple de sortie du simulateur de flux (`reports/stream_demo.txt`) :

```
[ALERTE] t=   146344s     94.82 €  p=1.000  VRAIE FRAUDE  | raisons : V14 (+4.75), V17 (+2.29), V10 (+1.35)
[RATÉE ] t=   146998s      8.00 €  p=0.010
400 transactions | 57 alertes (57 vraies, 0 fausses) | 18 fraudes ratées | latence moyenne 12.5 ms
```

Ce flux de démonstration est enrichi en fraudes pour être lisible. Les chiffres de référence sont ceux du tableau Résultats.

## Limites et pistes

- **Petit nombre de fraudes** : 57 en validation et 75 en test. Les chiffres ont une incertitude de quelques points. Une validation croisée temporelle donnerait un intervalle.
- **Variables anonymisées** : V1 à V28 sont des composantes PCA. Les explications SHAP indiquent quelles composantes pèsent, pas un motif métier lisible comme « pays inhabituel ».
- **Hypothèse de coût** : 5 € par vérification est une hypothèse. Le dashboard permet de la faire varier.
- **Pistes** : variables comportementales par client (fréquence, écart au montant habituel), calibration des probabilités, suivi de la dérive des données en production, file de messages (Kafka) à la place du simulateur.

## Données

[Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud), Machine Learning Group de l'ULB et Worldline : 284 807 transactions de porteurs européens sur deux jours de septembre 2013, dont 492 fraudes. Licence ODbL. Le fichier CSV n'est pas versionné ; `reports/test_scores.parquet` contient la période de test notée, utilisée par le dashboard.

---
Asmae El-Hakioui · élève ingénieure IA et Données, ENSAM Meknès · [GitHub](https://github.com/asmaeelhakioui-hub)

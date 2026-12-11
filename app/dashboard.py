"""Tableau de bord de l'analyste fraude.

Lancer :  streamlit run app/dashboard.py   (depuis la racine, avec PYTHONPATH=src)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fraud.cost import cost_report  # noqa: E402
from fraud.predictor import FraudPredictor  # noqa: E402

VIOLET, CORAL, MINT, INK = "#5b3fd0", "#e4606f", "#3bbf7e", "#2b2240"

st.set_page_config(page_title="Détection de fraude", layout="wide")


@st.cache_resource
def load_predictor():
    return FraudPredictor(ROOT / "models")


@st.cache_data
def load_data():
    df = pd.read_parquet(ROOT / "reports" / "test_scores.parquet").reset_index(names="tx_id")
    df["heure"] = ((df["Time"] % 86400) // 3600).astype(int)
    comp = pd.read_csv(ROOT / "reports" / "model_comparison.csv")
    metrics = json.loads((ROOT / "reports" / "metrics.json").read_text(encoding="utf-8"))
    return df, comp, metrics


@st.cache_data
def cost_curve(scores, y, amounts, review_cost):
    from scipy.special import expit

    ths = expit(np.linspace(-9, 9, 300))
    costs = [cost_report(y, scores, amounts, t, review_cost).total_cost for t in ths]
    return ths, np.array(costs)


pred = load_predictor()
df, comp, metrics = load_data()
y, s, a = df["Class"].values, df["score"].values, df["Amount"].values

st.title("Détection de fraude bancaire")
st.caption(f"Modèle {pred.meta['model_name']} · période de test : {len(df):,} transactions, "
           f"{int(y.sum())} fraudes · jeu de données ULB Credit Card Fraud (transactions européennes anonymisées)")

with st.sidebar:
    st.header("Réglages métier")
    review_cost = st.slider("Coût d'une vérification (€)", 1.0, 50.0, float(pred.meta["review_cost"]), 1.0,
                            help="Temps d'analyste et gêne client pour chaque alerte.")
    mode = st.radio("Seuil", ["Seuil du modèle (réglé sur la validation)", "Optimal pour ce coût", "Manuel"])
    ths, costs = cost_curve(s, y, a, review_cost)
    if mode.startswith("Seuil du modèle"):
        thr = pred.threshold
    elif mode == "Optimal pour ce coût":
        thr = float(ths[int(np.argmin(costs))])
        st.caption("Calculé sur la période affichée : utile pour explorer, pas pour évaluer.")
    else:
        thr = st.slider("Seuil de probabilité", 0.01, 0.99, float(pred.threshold), 0.01)

rep = cost_report(y, s, a, thr, review_cost)
c1, c2, c3, c4 = st.columns(4)
c1.metric("Fraudes détectées", f"{rep.tp} / {rep.tp + rep.fn}", f"rappel {rep.recall:.0%}")
c2.metric("Alertes justes", f"{rep.precision:.0%}", f"{rep.fp} fausses alertes", delta_color="off")
c3.metric("Montant de fraude bloqué", f"{rep.fraud_amount_caught:,.0f} €", f"sur {rep.fraud_amount_total:,.0f} €",
          delta_color="off")
c4.metric("Économie nette", f"{rep.savings:,.0f} €", f"{rep.savings_pct:.0%} vs sans modèle")

left, right = st.columns([3, 2])
with left:
    st.subheader("Coût total selon le seuil")
    fig = go.Figure()
    fig.add_scatter(x=ths, y=costs, mode="lines", line=dict(color=VIOLET, width=3), name="Coût avec le modèle")
    fig.add_hline(y=rep.baseline_cost, line=dict(color=CORAL, dash="dash"), annotation_text="Sans modèle")
    fig.add_scatter(x=[thr], y=[rep.total_cost], mode="markers", marker=dict(color=INK, size=11), name="Seuil actuel")
    fig.update_layout(xaxis=dict(type="log", title="Seuil (échelle log)"), yaxis_title="Coût (€)", height=360,
                      margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=1.1))
    st.plotly_chart(fig, use_container_width=True)
with right:
    st.subheader("Matrice de confusion")
    cm = pd.DataFrame([[rep.tn, rep.fp], [rep.fn, rep.tp]], index=["Normale", "Fraude"],
                      columns=["Autorisée", "Alerte"])
    st.dataframe(cm, use_container_width=True)
    st.markdown(f"**Seuil appliqué : {thr:.3f}**  \nCoût total : {rep.total_cost:,.0f} € "
                f"(fraudes ratées + {rep.tp + rep.fp} vérifications à {review_cost:.0f} €)")

st.subheader("File d'alertes")
alerts = df[df["score"] >= thr].sort_values("score", ascending=False)
view = alerts[["tx_id", "heure", "Amount", "score", "Class"]].rename(
    columns={"tx_id": "Transaction", "heure": "Heure", "Amount": "Montant (€)", "score": "Probabilité",
             "Class": "Fraude réelle"})
view["Fraude réelle"] = view["Fraude réelle"].map({1: "oui", 0: "non"})
st.dataframe(view, use_container_width=True, hide_index=True, height=260,
             column_config={"Probabilité": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.3f")})

st.subheader("Pourquoi cette alerte ?")
choices = alerts["tx_id"].tolist() or df.sort_values("score", ascending=False)["tx_id"].head(20).tolist()
tx = st.selectbox("Transaction à expliquer", choices,
                  format_func=lambda i: f"#{i} · {df.loc[i, 'Amount']:.2f} € · p={df.loc[i, 'score']:.3f}")
row = df.loc[[tx]]
reasons = pd.DataFrame(pred.explain(row, top_k=8)[0])
fig2 = go.Figure(go.Bar(
    x=reasons["impact"][::-1], y=[f"{l} = {v:.2f}" for l, v in zip(reasons["label"][::-1], reasons["value"][::-1])],
    orientation="h", marker_color=[CORAL if v > 0 else MINT for v in reasons["impact"][::-1]]))
fig2.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10),
                   xaxis_title="Contribution SHAP (positif = pousse vers la fraude)")
st.plotly_chart(fig2, use_container_width=True)

with st.expander("Comparaison des modèles (période de test)"):
    st.dataframe(comp.round(3), use_container_width=True, hide_index=True)
    st.caption("Le modèle de production est choisi sur la PR-AUC de validation ; le test n'intervient dans aucun choix.")

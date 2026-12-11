"""API de notation des transactions en temps réel.

Lancer :  uvicorn api.main:app --reload   (depuis la racine, avec PYTHONPATH=src)
Doc interactive : http://localhost:8000/docs
"""
import time
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, create_model

from fraud.config import MODEL_DIR
from fraud.predictor import FraudPredictor

_state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    _state["predictor"] = FraudPredictor(MODEL_DIR)
    yield
    _state.clear()


app = FastAPI(
    title="API de détection de fraude bancaire",
    description="Note chaque transaction, décide d'une alerte selon un seuil réglé sur le coût, et explique la décision (SHAP).",
    version="1.0.0",
    lifespan=lifespan,
)

# Schéma d'entrée : Time, V1..V28, Amount (format du jeu de données ULB).
_fields = {"Time": (float, Field(..., ge=0, description="Secondes depuis le début de la période"))}
_fields.update({f"V{i}": (float, Field(..., description=f"Composante PCA V{i}")) for i in range(1, 29)})
_fields["Amount"] = (float, Field(..., ge=0, description="Montant en euros"))
Transaction = create_model("Transaction", **_fields)


class Reason(BaseModel):
    feature: str
    label: str
    value: float
    impact: float
    direction: str


class Prediction(BaseModel):
    fraud_probability: float
    alert: bool
    decision: str
    threshold: float
    model: str
    reasons: list[Reason]
    latency_ms: float


def _predictor() -> FraudPredictor:
    if "predictor" not in _state:
        raise HTTPException(503, "Modèle non chargé")
    return _state["predictor"]


@app.get("/health")
def health():
    p = _predictor()
    return {"status": "ok", "model": p.meta["model_name"], "threshold": p.threshold,
            "trained_at": p.meta.get("trained_at")}


def _score(rows: list[dict], explain: bool) -> list[Prediction]:
    p = _predictor()
    t0 = time.perf_counter()
    df = pd.DataFrame(rows)
    probs = p.score(df)
    reasons = p.explain(df) if explain else [[] for _ in rows]
    ms = (time.perf_counter() - t0) * 1000 / max(len(rows), 1)
    return [
        Prediction(
            fraud_probability=round(float(pr), 6),
            alert=bool(pr >= p.threshold),
            decision="ALERTE : bloquer et vérifier" if pr >= p.threshold else "OK : autoriser",
            threshold=p.threshold,
            model=p.meta["model_name"],
            reasons=r,
            latency_ms=round(ms, 2),
        )
        for pr, r in zip(probs, reasons)
    ]


@app.post("/predict", response_model=Prediction)
def predict(tx: Transaction, explain: bool = True):  # type: ignore[valid-type]
    """Note une transaction. `explain=true` ajoute les 5 variables qui ont le plus pesé."""
    return _score([tx.model_dump()], explain)[0]


@app.post("/predict/batch", response_model=list[Prediction])
def predict_batch(txs: list[Transaction], explain: bool = False):  # type: ignore[valid-type]
    """Note un lot de transactions (jusqu'à 10 000)."""
    if len(txs) > 10_000:
        raise HTTPException(413, "Lot limité à 10 000 transactions")
    return _score([t.model_dump() for t in txs], explain)

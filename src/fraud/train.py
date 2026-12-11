"""Entraînement, comparaison des modèles et choix du seuil selon le coût.

Usage :  python -m fraud.train   (depuis le dossier src/, ou avec PYTHONPATH=src)
"""
import json
import time

import joblib
import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import DATA_PATH, FIG_DIR, MODEL_DIR, RANDOM_STATE, REPORT_DIR, REVIEW_COST, TRAIN_FRAC, VAL_FRAC
from .cost import best_threshold, candidate_thresholds, cost_report
from .features import FEATURES, RAW_COLS, build_features

COLORS = {
    "XGBoost": "#5b3fd0",
    "LightGBM": "#3bbf7e",
    "Régression logistique": "#e4a23b",
    "Autoencodeur": "#e4606f",
    "Isolation Forest": "#8a8fa3",
}


def load_and_split():
    df = pd.read_csv(DATA_PATH).sort_values("Time", kind="stable").reset_index(drop=True)
    n = len(df)
    i1, i2 = int(n * TRAIN_FRAC), int(n * (TRAIN_FRAC + VAL_FRAC))
    return df.iloc[:i1], df.iloc[i1:i2], df.iloc[i2:]


class AutoEncoderScorer:
    """Autoencodeur entraîné uniquement sur des transactions normales.
    Score = erreur de reconstruction (une fraude se reconstruit mal)."""

    def __init__(self):
        self.scaler = StandardScaler()
        self.net = MLPRegressor(hidden_layer_sizes=(20, 8, 20), activation="relu", max_iter=40,
                                early_stopping=True, random_state=RANDOM_STATE)

    def fit(self, X, y):
        Xn = X[y == 0]
        Xn = Xn.sample(min(len(Xn), 80_000), random_state=RANDOM_STATE)
        Z = self.scaler.fit_transform(Xn)
        self.net.fit(Z, Z)
        return self

    def score(self, X):
        Z = self.scaler.transform(X)
        return ((self.net.predict(Z) - Z) ** 2).mean(axis=1)


def main():
    t0 = time.time()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    train, val, test = load_and_split()
    Xtr, Xva, Xte = (build_features(d) for d in (train, val, test))
    ytr, yva, yte = (d["Class"].values for d in (train, val, test))
    print(f"Train {len(train):,} ({ytr.sum()} fraudes) | Val {len(val):,} ({yva.sum()}) | Test {len(test):,} ({yte.sum()})")

    pos, neg = ytr.sum(), len(ytr) - ytr.sum()
    spw = float(np.sqrt(neg / pos))  # pondération modérée de la classe rare

    models = {}

    print("→ Régression logistique")
    lr = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000))
    lr.fit(Xtr, ytr)
    models["Régression logistique"] = ("supervisé", lr, lambda m, X: m.predict_proba(X)[:, 1])

    print("→ XGBoost")
    xg = xgb.XGBClassifier(n_estimators=600, max_depth=5, learning_rate=0.05, subsample=0.8,
                           colsample_bytree=0.8, min_child_weight=3, scale_pos_weight=spw,
                           tree_method="hist", eval_metric="aucpr", early_stopping_rounds=60,
                           n_jobs=2, random_state=RANDOM_STATE)
    xg.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
    models["XGBoost"] = ("supervisé", xg, lambda m, X: m.predict_proba(X)[:, 1])

    print("→ LightGBM")
    lg = lgb.LGBMClassifier(n_estimators=600, learning_rate=0.03, num_leaves=31, subsample=0.8,
                            subsample_freq=1, colsample_bytree=0.8, scale_pos_weight=spw,
                            n_jobs=2, random_state=RANDOM_STATE, verbose=-1)
    lg.fit(Xtr, ytr, eval_set=[(Xva, yva)], eval_metric="average_precision",
           callbacks=[lgb.early_stopping(60, verbose=False)])
    models["LightGBM"] = ("supervisé", lg, lambda m, X: m.predict_proba(X)[:, 1])

    print("→ Isolation Forest (non supervisé)")
    iso = IsolationForest(n_estimators=300, contamination="auto", n_jobs=2, random_state=RANDOM_STATE)
    iso.fit(Xtr)
    models["Isolation Forest"] = ("non supervisé", iso, lambda m, X: -m.score_samples(X))

    print("→ Autoencodeur (non supervisé)")
    ae = AutoEncoderScorer().fit(Xtr, ytr)
    models["Autoencodeur"] = ("non supervisé", ae, lambda m, X: m.score(X))

    rows, test_scores = [], {}
    for name, (kind, m, f) in models.items():
        s_va, s_te = f(m, Xva), f(m, Xte)
        test_scores[name] = s_te
        thr = best_threshold(yva, s_va, val["Amount"], REVIEW_COST).threshold
        rep = cost_report(yte, s_te, test["Amount"], thr, REVIEW_COST)
        val_cost = cost_report(yva, s_va, val["Amount"], thr, REVIEW_COST).total_cost
        rows.append({
            "modèle": name, "type": kind,
            "roc_auc": roc_auc_score(yte, s_te),
            "pr_auc": average_precision_score(yte, s_te),
            "precision": rep.precision, "recall": rep.recall,
            "alertes": rep.tp + rep.fp, "fraudes_detectees": rep.tp, "fraudes_ratees": rep.fn,
            "cout_test": rep.total_cost, "economie_test": rep.savings, "economie_pct": rep.savings_pct,
            "pr_auc_val": average_precision_score(yva, s_va), "cout_val": val_cost, "seuil": thr,
        })
        print(f"   {name:24s} PR-AUC={rows[-1]['pr_auc']:.3f}  rappel={rep.recall:.2%}  "
              f"précision={rep.precision:.2%}  économie={rep.savings_pct:.1%}")

    comp = pd.DataFrame(rows).sort_values("pr_auc_val", ascending=False)
    comp.round(4).to_csv(REPORT_DIR / "model_comparison.csv", index=False)

    # Modèle de production : le meilleur modèle à arbres selon la PR-AUC de VALIDATION
    # (critère stable, indépendant du seuil). Le seuil est ensuite réglé sur le coût.
    # La période de test n'intervient dans aucun choix.
    prod_name = comp[comp["modèle"].isin(["XGBoost", "LightGBM"])].iloc[0]["modèle"]
    prod = models[prod_name][1]
    thr = float(comp.set_index("modèle").loc[prod_name, "seuil"])
    s_te = test_scores[prod_name]
    tuned = cost_report(yte, s_te, test["Amount"], thr, REVIEW_COST)
    default = cost_report(yte, s_te, test["Amount"], 0.5, REVIEW_COST)

    joblib.dump(prod, MODEL_DIR / "model.joblib")
    meta = {
        "model_name": prod_name, "threshold": thr, "review_cost": REVIEW_COST,
        "features": FEATURES, "trained_at": time.strftime("%Y-%m-%d %H:%M"),
        "n_train": int(len(train)), "split": "temporel 60/20/20",
    }
    (MODEL_DIR / "metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    metrics = {
        "production_model": prod_name, "review_cost": REVIEW_COST,
        "test_period": {"transactions": int(len(test)), "frauds": int(yte.sum()),
                        "fraud_amount": round(float(test.loc[yte == 1, "Amount"].sum()), 2)},
        "roc_auc": round(float(roc_auc_score(yte, s_te)), 4),
        "pr_auc": round(float(average_precision_score(yte, s_te)), 4),
        "cost_tuned_threshold": tuned.to_dict(),
        "default_threshold_0_5": default.to_dict(),
    }
    (REPORT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    # Période de test notée, utilisée par le dashboard et le simulateur de flux.
    out = test[RAW_COLS].astype("float32")
    out["Class"] = test["Class"].astype("int8").values
    out["score"] = s_te.astype("float32")
    out.to_parquet(REPORT_DIR / "test_scores.parquet", index=False)

    make_figures(comp, test_scores, yte, test, prod, prod_name, Xte, thr)
    print(f"\nProduction : {prod_name} | seuil {thr:.4f} | économie {tuned.savings:,.0f} € "
          f"({tuned.savings_pct:.1%}) | {time.time() - t0:.0f} s")


def make_figures(comp, test_scores, yte, test, prod, prod_name, Xte, thr):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False,
                         "axes.spines.right": False, "figure.dpi": 130})

    # 1. Courbes précision-rappel
    fig, ax = plt.subplots(figsize=(7, 5))
    for name in comp["modèle"]:
        p, r, _ = precision_recall_curve(yte, test_scores[name])
        ap = average_precision_score(yte, test_scores[name])
        ax.plot(r, p, lw=2.4 if name == prod_name else 1.6, color=COLORS[name], label=f"{name} (PR-AUC {ap:.3f})")
    ax.set(xlabel="Rappel (part des fraudes détectées)", ylabel="Précision (part des alertes justes)",
           title="Précision-rappel sur la période de test", xlim=(0, 1), ylim=(0, 1.02))
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(0.0, 0.7))
    fig.tight_layout(); fig.savefig(FIG_DIR / "pr_curves.png"); plt.close(fig)

    # 2. Coût total selon le seuil
    s, a = test_scores[prod_name], test["Amount"].values
    from scipy.special import expit
    ths = expit(np.linspace(-9, 9, 500))  # grille dense, régulière en échelle logit
    costs = [cost_report(yte, s, a, t, REVIEW_COST).total_cost for t in ths]
    base = float(a[yte == 1].sum())
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(ths, costs, color=COLORS[prod_name], lw=2.2, label=f"Coût avec {prod_name}")
    ax.axhline(base, color="#e4606f", ls="--", lw=1.4, label="Sans modèle (toutes les fraudes perdues)")
    ax.axvline(thr, color="#2b2240", lw=1, ls=":")
    c_thr = cost_report(yte, s, a, thr, REVIEW_COST).total_cost
    ax.scatter([thr], [c_thr], color="#2b2240", zorder=3)
    ax.annotate(f"seuil choisi sur la validation : {thr:.3f}\ncoût test : {c_thr:,.0f} €", (thr, c_thr),
                xytext=(thr, 0.62), textcoords=("data", "axes fraction"), fontsize=10, ha="center",
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="none"),
                arrowprops=dict(arrowstyle="-", color="#2b2240", lw=0.8))
    ax.set_xscale("logit")
    ax.set(xlabel="Seuil de probabilité (échelle logit)", ylabel="Coût total (€)",
           title="Coût total sur la période de test selon le seuil")
    ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(FIG_DIR / "cost_curve.png"); plt.close(fig)

    # 3. Importance SHAP
    import shap
    sample = Xte.sample(3000, random_state=RANDOM_STATE)
    frauds = Xte[yte == 1]
    sample = pd.concat([sample, frauds]).drop_duplicates()
    sv = shap.TreeExplainer(prod).shap_values(sample)
    if isinstance(sv, list):
        sv = sv[1]
    shap.summary_plot(sv, sample, max_display=12, show=False, plot_size=(7.5, 5.5))
    plt.title(f"Variables qui pèsent le plus dans {prod_name} (SHAP)")
    plt.tight_layout(); plt.savefig(FIG_DIR / "shap_summary.png"); plt.close("all")


if __name__ == "__main__":
    main()

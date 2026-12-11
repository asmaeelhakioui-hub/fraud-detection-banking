"""Rejoue la période de test comme un flux de paiements vers l'API.

Usage :  python scripts/stream_simulator.py --rate 50 --limit 2000
(l'API doit tourner sur http://localhost:8000)
"""
import argparse
import time
from pathlib import Path

import httpx
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--rate", type=float, default=50, help="transactions par seconde")
    ap.add_argument("--limit", type=int, default=2000)
    ap.add_argument("--with-frauds", action="store_true", help="enrichir le flux en fraudes pour la démo")
    args = ap.parse_args()

    df = pd.read_parquet(ROOT / "reports" / "test_scores.parquet")
    if args.with_frauds:
        frauds = df[df.Class == 1]
        normals = df[df.Class == 0].sample(args.limit - len(frauds), random_state=0)
        df = pd.concat([frauds, normals]).sort_values("Time")
    df = df.head(args.limit)
    cols = ["Time", *[f"V{i}" for i in range(1, 29)], "Amount"]

    stats = {"n": 0, "alerts": 0, "tp": 0, "fp": 0, "fn": 0, "lat": 0.0}
    with httpx.Client(base_url=args.url, timeout=10) as client:
        for _, row in df.iterrows():
            r = client.post("/predict", params={"explain": "true"}, json=row[cols].to_dict()).json()
            stats["n"] += 1
            stats["lat"] += r["latency_ms"]
            truth = int(row["Class"])
            if r["alert"]:
                stats["alerts"] += 1
                stats["tp" if truth else "fp"] += 1
                top = ", ".join(f"{x['label']} ({x['impact']:+.2f})" for x in r["reasons"][:3])
                tag = "VRAIE FRAUDE" if truth else "fausse alerte"
                print(f"[ALERTE] t={row['Time']:>9.0f}s  {row['Amount']:>8.2f} €  p={r['fraud_probability']:.3f}  "
                      f"{tag:13s} | raisons : {top}")
            elif truth:
                stats["fn"] += 1
                print(f"[RATÉE ] t={row['Time']:>9.0f}s  {row['Amount']:>8.2f} €  p={r['fraud_probability']:.3f}")
            time.sleep(1 / args.rate)

    n = stats["n"]
    print(f"\n{n} transactions | {stats['alerts']} alertes ({stats['tp']} vraies, {stats['fp']} fausses) | "
          f"{stats['fn']} fraudes ratées | latence moyenne {stats['lat'] / n:.1f} ms")


if __name__ == "__main__":
    main()

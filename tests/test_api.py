from fastapi.testclient import TestClient

import api.main as api_main


def client(model_dir, monkeypatch):
    monkeypatch.setattr(api_main, "MODEL_DIR", model_dir)
    return TestClient(api_main.app)


def tx(raw, i):
    return raw.drop(columns=["Class"]).iloc[i].to_dict()


def test_health(model_dir, monkeypatch):
    with client(model_dir, monkeypatch) as c:
        r = c.get("/health")
        assert r.status_code == 200 and r.json()["status"] == "ok"


def test_predict_fraud_is_flagged_and_explained(model_dir, monkeypatch, raw):
    i = int(raw.index[raw["Class"] == 1][0])
    with client(model_dir, monkeypatch) as c:
        body = c.post("/predict", json=tx(raw, i)).json()
    assert body["alert"] is True
    assert len(body["reasons"]) == 5
    assert body["reasons"][0]["feature"] == "V14"


def test_batch(model_dir, monkeypatch, raw):
    with client(model_dir, monkeypatch) as c:
        r = c.post("/predict/batch", json=[tx(raw, i) for i in range(20)])
    assert r.status_code == 200 and len(r.json()) == 20


def test_rejects_negative_amount(model_dir, monkeypatch, raw):
    bad = tx(raw, 0) | {"Amount": -5}
    with client(model_dir, monkeypatch) as c:
        assert c.post("/predict", json=bad).status_code == 422

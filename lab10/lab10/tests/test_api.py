def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True


def test_predict_valid_input(client, valid_pixels):
    resp = client.post("/predict", json={"pixels": valid_pixels})
    assert resp.status_code == 200
    body = resp.json()
    assert "predicted_class" in body
    assert len(body["probabilities"]) == 10
    assert abs(sum(body["probabilities"]) - 1.0) < 1e-4


def test_predict_rejects_wrong_row_count(client):
    bad = [[0.0] * 28 for _ in range(10)]  # only 10 rows
    resp = client.post("/predict", json={"pixels": bad})
    assert resp.status_code == 400
    assert "rows" in resp.json()["detail"]


def test_predict_rejects_wrong_col_count(client):
    bad = [[0.0] * 10 for _ in range(28)]  # only 10 cols
    resp = client.post("/predict", json={"pixels": bad})
    assert resp.status_code == 400
    assert "columns" in resp.json()["detail"]


def test_predict_rejects_out_of_range_pixels(client):
    bad = [[2.5] * 28 for _ in range(28)]
    resp = client.post("/predict", json={"pixels": bad})
    assert resp.status_code == 400
    assert "[0.0, 1.0]" in resp.json()["detail"]


def test_predict_rejects_missing_field(client):
    resp = client.post("/predict", json={})
    assert resp.status_code == 422  # FastAPI/pydantic schema-level error, not our 400

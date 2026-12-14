from fastapi.testclient import TestClient
from battery_prediction.api.app import create_app

def test_health_without_models(tmp_path):
    client = TestClient(create_app(tmp_path))
    assert client.get("/health").status_code == 503

def test_root(tmp_path):
    client = TestClient(create_app(tmp_path))
    assert client.get("/").status_code == 200

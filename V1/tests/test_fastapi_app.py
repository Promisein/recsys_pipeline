import sys
from pathlib import Path

from fastapi.testclient import TestClient

sys.path.append(str(Path(__file__).resolve().parents[1]))

from online.main.s1_server import app


def test_health_route_returns_ok():
    client = TestClient(app)

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_frontend_root_is_served():
    client = TestClient(app)

    response = client.get("/")

    assert response.status_code == 200
    assert "Recsys Pipeline" in response.text

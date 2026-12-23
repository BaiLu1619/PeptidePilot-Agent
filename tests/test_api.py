from fastapi.testclient import TestClient

from peptidepilot.api import app

client = TestClient(app)


def test_health_and_tools():
    health = client.get("/api/health")
    assert health.status_code == 200
    tools = client.get("/api/tools").json()
    names = {item["name"] for item in tools}
    assert {"compile_constraints", "generate_candidates", "pareto_select"} <= names


def test_design_endpoint():
    response = client.post(
        "/api/design",
        json={
            "prompt": "生成4条长度为12-16 aa的广谱抗菌肽",
            "provider": "rules",
            "generator_backend": "amp-diffusion",
        },
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["candidates"]
    assert payload["trace"]

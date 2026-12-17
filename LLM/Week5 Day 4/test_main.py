from types import SimpleNamespace

from fastapi.testclient import TestClient

from llm_client import get_llm_client
from main import app


# Create a fake asynchronous Gemini client.
class FakeModels:
    async def generate_content(self, model, contents):
        return SimpleNamespace(text=f"Fake Gemini response to: {contents}")


class FakeAio:
    def __init__(self):
        self.models = FakeModels()


class FakeClient:
    def __init__(self):
        self.aio = FakeAio()


# Override the real Gemini dependency.
def override_llm_client():
    return FakeClient()


app.dependency_overrides[get_llm_client] = override_llm_client

client = TestClient(app)


def test_chat_with_fake_client():
    response = client.post(
        "/chat",
        json={"message": "Hello Gemini"},
    )

    assert response.status_code == 200

    data = response.json()

    assert data["message"] == "Hello Gemini"
    assert data["response"] == "Fake Gemini response to: Hello Gemini"
    assert data["model"] == "gemini-3.5-flash-lite"


# Remove dependency overrides after testing.
def teardown_module():
    app.dependency_overrides.clear()

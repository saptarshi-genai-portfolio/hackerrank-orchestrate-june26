import socket
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import requests
from google import genai
from PIL import Image

# Allow `from code...` imports when running pytest from the repo root.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from code import vlm_client
from code.providers import debug_log


def _make_image(path: Path, size=(32, 24), color=(200, 100, 50), fmt="JPEG"):
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGB", size, color=color)
    image.save(path, format=fmt)
    return path


@pytest.fixture
def make_image():
    return _make_image


@pytest.fixture
def valid_image(tmp_path):
    return _make_image(tmp_path / "img_1.jpg")


@pytest.fixture
def valid_png(tmp_path):
    return _make_image(tmp_path / "img_2.png", fmt="PNG")


@pytest.fixture
def corrupt_image(tmp_path):
    path = tmp_path / "broken.jpg"
    path.write_bytes(b"this is not an image")
    return path


@pytest.fixture
def zero_byte_image(tmp_path):
    path = tmp_path / "empty.jpg"
    path.write_bytes(b"")
    return path


@pytest.fixture
def valid_images():
    return [
        {"image_id": "img_1", "data_url": "data:image/jpeg;base64,AAAA"},
    ]


@pytest.fixture
def valid_images_two():
    return [
        {"image_id": "img_1", "data_url": "data:image/jpeg;base64,AAAA"},
        {"image_id": "img_2", "data_url": "data:image/png;base64,BBBB"},
    ]


@pytest.fixture
def applicable_requirements():
    return [
        {
            "requirement_id": "REQ_GENERAL_OBJECT_PART",
            "claim_object": "all",
            "applies_to": "general claim review",
            "minimum_image_evidence": "The claimed object and relevant part should be visible clearly enough.",
        },
        {
            "requirement_id": "REQ_CAR_BODY_PANEL",
            "claim_object": "car",
            "applies_to": "dent or scratch",
            "minimum_image_evidence": "The claimed car panel or bumper should be visible from an angle where damage can be assessed.",
        },
    ]


@pytest.fixture
def user_history():
    return {
        "past_claim_count": 3,
        "rejected_claim": 1,
        "last_90_days_claim_count": 2,
        "history_flags": "none",
        "history_summary": "Mostly accepted prior claims.",
    }


# --- Step 5 fixtures (additive; keep the existing 129 tests green) -----------


@pytest.fixture(autouse=True)
def offline_safety_net(monkeypatch, tmp_path):
    """Block real provider clients and network calls; isolate provider env vars."""

    def _forbid_genai_client(*args, **kwargs):
        raise RuntimeError("Real genai.Client use is forbidden in tests")

    def _forbid_network(*args, **kwargs):
        raise RuntimeError("Network access is forbidden in tests")

    def _forbid_http(self, method, url, *args, **kwargs):
        raise RuntimeError("HTTP network access is forbidden in tests")

    monkeypatch.setattr(genai, "Client", _forbid_genai_client)
    monkeypatch.setattr(socket.socket, "connect", _forbid_network)
    monkeypatch.setattr(socket, "create_connection", _forbid_network)
    monkeypatch.setattr(requests.Session, "request", _forbid_http)
    monkeypatch.setattr(debug_log, "LOGS_DIR", tmp_path / "logs")

    # Isolate tests from developer environment variables.
    monkeypatch.setenv("DEFAULT_PROVIDER", "google")
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("LLM_REQUEST_INTERVAL", "0")
    for var in (
        "OLLAMA_HOST",
        "OLLAMA_API_KEY",
        "OLLAMA_MODEL",
        "OLLAMA_TIMEOUT",
        "OLLAMA_NUM_CTX",
        "OLLAMA_KEEP_ALIVE",
        "OLLAMA_MAX_IMAGE_DIM",
        "OLLAMA_REPEAT_PENALTY",
        "GEMINI_MAX_IMAGE_DIM",
    ):
        monkeypatch.delenv(var, raising=False)


@pytest.fixture(autouse=True)
def step5_request_interval(monkeypatch):
    """No test sleeps, and module-level rate-limit state never leaks."""
    monkeypatch.setenv("LLM_REQUEST_INTERVAL", "0")
    vlm_client._last_call_time = None
    yield
    vlm_client._last_call_time = None


@pytest.fixture(autouse=True)
def dotenv_calls(monkeypatch):
    """Never open the real .env; record the two load attempts instead."""
    calls = []

    def fake_load_dotenv(dotenv_path=None, **kwargs):
        calls.append(dotenv_path)
        return False

    monkeypatch.setattr(vlm_client, "load_dotenv", fake_load_dotenv)
    return calls


@pytest.fixture
def sleep_recorder(monkeypatch):
    calls = []
    monkeypatch.setattr(vlm_client, "_sleep", lambda seconds: calls.append(seconds))
    return calls


@pytest.fixture
def fake_clock(monkeypatch):
    clock = {"now": 1000.0}
    monkeypatch.setattr(vlm_client, "_now", lambda: clock["now"])
    return clock


@pytest.fixture
def genai_stub(monkeypatch):
    state = {
        "calls": [],
        "client_kwargs": {},
        "response": SimpleNamespace(parsed={"ok": True}, text=None),
    }

    class FakeModels:
        def generate_content(self, **kwargs):
            state["calls"].append(kwargs)
            response = state["response"]
            if isinstance(response, Exception):
                raise response
            return response

    class FakeClient:
        def __init__(self, **kwargs):
            state["client_kwargs"] = kwargs
            self.models = FakeModels()

    monkeypatch.setattr(vlm_client.genai, "Client", FakeClient)
    return state


@pytest.fixture
def write_dotenv():
    def _write(path, **values):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            "\n".join(f"{key}={value}" for key, value in values.items()) + "\n",
            encoding="utf-8",
        )
        return path

    return _write


@pytest.fixture
def observed_vlm_response():
    """Deterministic response shaped like the tuned car/front-bumper result."""
    return {
        "per_image_observations": [
            {
                "image_id": "img_2",
                "observations": "A scratch is visible on the front bumper.",
                "quality_issues": [],
            }
        ],
        "requirement_checks": [
            {
                "requirement_id": "REQ_GENERAL_OBJECT_PART",
                "satisfied": True,
                "image_ids": ["img_2"],
                "reason": "Object and part are visible.",
            },
            {
                "requirement_id": "REQ_GENERAL_MULTI_IMAGE",
                "satisfied": True,
                "image_ids": ["img_1", "img_2"],
                "reason": "Multiple angles provided.",
            },
            {
                "requirement_id": "REQ_CAR_BODY_PANEL",
                "satisfied": True,
                "image_ids": ["img_2"],
                "reason": "Front bumper is clearly shown.",
            },
            {
                "requirement_id": "REQ_REVIEW_TRUST",
                "satisfied": True,
                "image_ids": ["img_2"],
                "reason": "No manipulation or injected text observed.",
            },
        ],
        "valid_image": True,
        "evidence_standard_met": True,
        "evidence_standard_met_reason": "The front bumper is clearly shown in img_2.",
        "issue_type": "scratch",
        "object_part": "front_bumper",
        "severity": "low",
        "claim_status": "supported",
        "claim_status_justification": "Scratch visible on the front bumper in img_2.",
        "supporting_image_ids": ["img_2"],
        "risk_flags": ["none"],
    }

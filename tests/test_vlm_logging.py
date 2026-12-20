import base64
import json
from types import SimpleNamespace

import pytest
import requests

from code.prompt_builder import build_response_schema
from code.providers import debug_log, ollama as ollama_provider
from code.vlm_client import VLMEmptyResponse, VLMInvalidJSON, call_vlm


def _read_entries():
    log_path = debug_log.LOGS_DIR / debug_log.LOG_FILE_NAME
    assert log_path.exists()
    return [
        json.loads(line)
        for line in log_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


class _FakeResponse:
    def __init__(self, status_code=200, json_data=None, text=""):
        self.status_code = status_code
        self._json_data = json_data
        self.text = text

    def json(self):
        return self._json_data


def _image_prompt():
    raw = b"binary-image-payload"
    b64 = base64.b64encode(raw).decode("ascii")
    return b64, {
        "system_prompt": "system instructions",
        "user_content": [
            {"type": "text", "text": "Header"},
            {"type": "text", "text": "Image [img_1]:"},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
        ],
        "response_schema": build_response_schema("car"),
    }


def test_ollama_success_logs_redacted_payload_and_response(monkeypatch):
    b64, prompt = _image_prompt()
    monkeypatch.setenv("DEFAULT_PROVIDER", "ollama")
    monkeypatch.setenv("OLLAMA_MODEL", "qwen2.5vl:3b")
    monkeypatch.setenv("OLLAMA_API_KEY", "super-secret-ollama-key")
    monkeypatch.setattr(
        ollama_provider.requests,
        "post",
        lambda *a, **kw: _FakeResponse(
            json_data={
                "done": True,
                "done_reason": "stop",
                "prompt_eval_count": 100,
                "prompt_eval_cached_count": 20,
                "eval_count": 15,
                "message": {"role": "assistant", "content": '{"ok": true}'},
            }
        ),
    )

    assert call_vlm(prompt) == {"ok": True}

    entries = _read_entries()
    assert len(entries) == 1
    entry = entries[0]
    raw_log = (debug_log.LOGS_DIR / debug_log.LOG_FILE_NAME).read_text(encoding="utf-8")
    assert "super-secret-ollama-key" not in raw_log
    assert b64 not in raw_log

    assert entry["provider"] == "ollama"
    assert entry["model"] == "qwen2.5vl:3b"
    assert entry["status"] == "ok"
    assert entry["error"] is None
    assert entry["request"]["headers"]["Authorization"] == "[REDACTED]"
    assert entry["request"]["messages"][2]["images"][0]["__redacted_image__"] is True
    assert entry["request"]["messages"][2]["images"][0]["sent_in_payload"] is True
    assert entry["response"]["done_reason"] == "stop"
    assert entry["response"]["prompt_eval_cached_count"] == 20
    assert entry["response"]["raw_content"] == '{"ok": true}'
    assert entry["response"]["parsed_result"] == {"ok": True}


def test_ollama_empty_response_logs_and_reports_diagnostics(monkeypatch):
    _, prompt = _image_prompt()
    monkeypatch.setenv("DEFAULT_PROVIDER", "ollama")
    monkeypatch.setenv("OLLAMA_MODEL", "qwen2.5vl:3b")
    monkeypatch.setenv("OLLAMA_NUM_CTX", "8192")
    monkeypatch.setenv("OLLAMA_API_KEY", "secret-token")
    monkeypatch.setattr(
        ollama_provider.requests,
        "post",
        lambda *a, **kw: _FakeResponse(
            json_data={
                "done": True,
                "done_reason": "stop",
                "prompt_eval_count": 5574,
                "prompt_eval_cached_count": 1061,
                "eval_count": 0,
                "message": {"role": "assistant", "content": ""},
            }
        ),
    )

    with pytest.raises(VLMEmptyResponse) as exc_info:
        call_vlm(prompt)

    msg = str(exc_info.value)
    assert "done_reason='stop'" in msg
    assert "prompt_eval_count=5574" in msg
    assert "eval_count=0" in msg
    assert "num_ctx=8192" in msg
    assert "secret-token" not in msg

    entry = _read_entries()[0]
    assert entry["status"] == "error"
    assert entry["error"]["type"] == "VLMEmptyResponse"
    assert entry["response"]["raw_content"] == ""
    assert entry["response"]["eval_count"] == 0


def test_ollama_invalid_json_logs_raw_content_and_fence_flag(monkeypatch):
    _, prompt = _image_prompt()
    monkeypatch.setenv("DEFAULT_PROVIDER", "ollama")
    monkeypatch.setenv("OLLAMA_MODEL", "qwen2.5vl:3b")
    monkeypatch.setattr(
        ollama_provider.requests,
        "post",
        lambda *a, **kw: _FakeResponse(
            json_data={
                "done": True,
                "done_reason": "length",
                "prompt_eval_count": 500,
                "eval_count": 2048,
                "message": {"role": "assistant", "content": '```json\n{"a": 1'},
            }
        ),
    )

    with pytest.raises(VLMInvalidJSON) as exc_info:
        call_vlm(prompt)

    msg = str(exc_info.value)
    assert "done_reason='length'" in msg
    assert "fenced=True" in msg
    assert "content_len=15" in msg

    entry = _read_entries()[0]
    assert entry["status"] == "error"
    assert entry["error"]["type"] == "VLMInvalidJSON"
    assert entry["response"]["raw_content"] == '```json\n{"a": 1'


def test_ollama_http_error_and_timeout_logged(monkeypatch):
    _, prompt = _image_prompt()
    monkeypatch.setenv("DEFAULT_PROVIDER", "ollama")
    monkeypatch.setenv("OLLAMA_MODEL", "qwen2.5vl:3b")
    monkeypatch.setattr(
        ollama_provider.requests,
        "post",
        lambda *a, **kw: _FakeResponse(status_code=500, text="server exploded"),
    )
    with pytest.raises(RuntimeError, match="HTTP 500"):
        call_vlm(prompt)

    monkeypatch.setattr(
        ollama_provider.requests,
        "post",
        lambda *a, **kw: (_ for _ in ()).throw(requests.Timeout("slow")),
    )
    with pytest.raises(TimeoutError):
        call_vlm(prompt)

    entries = _read_entries()
    assert len(entries) == 2
    assert entries[0]["response"]["http_status"] == 500
    assert entries[0]["response"]["raw_body"] == "server exploded"
    assert entries[1]["error"]["type"] == "TimeoutError"


def test_google_success_and_invalid_provider_logged(monkeypatch, genai_stub):
    b64, prompt = _image_prompt()
    monkeypatch.setenv("GEMINI_API_KEY", "super-secret-gemini-key")
    genai_stub["response"] = SimpleNamespace(
        parsed={"ok": True},
        text=None,
        usage_metadata=SimpleNamespace(
            prompt_token_count=10, candidates_token_count=5, total_token_count=15
        ),
    )

    assert call_vlm(prompt) == {"ok": True}

    monkeypatch.setenv("DEFAULT_PROVIDER", "invalid-provider-token")
    with pytest.raises(ValueError, match="google, ollama"):
        call_vlm(prompt)

    entries = _read_entries()
    assert len(entries) == 2
    raw_log = (debug_log.LOGS_DIR / debug_log.LOG_FILE_NAME).read_text(encoding="utf-8")
    assert "super-secret-gemini-key" not in raw_log
    assert "invalid-provider-token" not in raw_log
    assert b64 not in raw_log

    assert entries[0]["provider"] == "google"
    assert entries[0]["status"] == "ok"
    assert entries[0]["response"]["parsed_result"] == {"ok": True}
    assert entries[0]["request"]["contents"][2]["__redacted_image__"] is True
    assert entries[0]["request"]["contents"][2]["sent_in_payload"] is True
    assert entries[1]["status"] == "error"
    assert entries[1]["error"]["type"] == "ValueError"


def test_logging_oserror_does_not_break_call_vlm(monkeypatch, genai_stub):
    monkeypatch.setattr(debug_log, "LOGS_DIR", "/proc/nonexistent_vlm_logs_dir")
    _, prompt = _image_prompt()
    assert call_vlm(prompt) == {"ok": True}

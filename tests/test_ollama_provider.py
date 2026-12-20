import base64
import json
import socket

import pytest
import requests

from code import vlm_client
from code.prompt_builder import RESPONSE_JSON_SCHEMA, build_response_schema
from code.providers import ollama as ollama_provider
from code.vlm_client import VLMEmptyResponse, VLMInvalidJSON, call_vlm, get_last_usage


def _prompt(user_content=None, **extra):
    prompt = {
        "system_prompt": "system instructions",
        "user_content": user_content
        if user_content is not None
        else [{"type": "text", "text": "hello"}],
    }
    prompt.update(extra)
    return prompt


class _FakeResponse:
    def __init__(self, status_code=200, json_data=None, text="", json_error=None):
        self.status_code = status_code
        self._json_data = json_data
        self.text = text
        self._json_error = json_error

    def json(self):
        if self._json_error is not None:
            raise self._json_error
        return self._json_data


def _install_requests_stub(monkeypatch, response_or_exc):
    calls = []

    def fake_post(url, json=None, headers=None, timeout=None):
        calls.append({"url": url, "json": json, "headers": headers, "timeout": timeout})
        if isinstance(response_or_exc, Exception):
            raise response_or_exc
        return response_or_exc

    monkeypatch.setattr(ollama_provider.requests, "post", fake_post)
    return calls


@pytest.fixture
def ollama_env(monkeypatch):
    monkeypatch.setenv("DEFAULT_PROVIDER", "ollama")
    monkeypatch.setenv("OLLAMA_MODEL", "llama3.2-vision")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)


class TestSafetyNetNetwork:
    def test_requests_post_is_blocked(self):
        with pytest.raises(RuntimeError, match="HTTP network access is forbidden in tests"):
            requests.post("http://example.com/api/chat", json={})

    def test_socket_create_connection_is_blocked(self):
        with pytest.raises(RuntimeError, match="Network access is forbidden in tests"):
            socket.create_connection(("example.com", 80), timeout=1)


class TestOllamaCallMapping:
    def test_success_payload_and_usage_mapping(self, monkeypatch, ollama_env):
        monkeypatch.setenv("LLM_MAX_OUTPUT_TOKENS", "256")
        monkeypatch.setenv("OLLAMA_NUM_CTX", "8192")
        monkeypatch.setenv("OLLAMA_KEEP_ALIVE", "5m")
        monkeypatch.setenv("OLLAMA_TIMEOUT", "45")
        schema = build_response_schema("car")
        response = _FakeResponse(
            json_data={
                "message": {"content": json.dumps({"claim_status": "supported"})},
                "prompt_eval_count": 120,
                "eval_count": 30,
            }
        )
        calls = _install_requests_stub(monkeypatch, response)

        result = call_vlm(_prompt(response_schema=schema))

        assert result == {"claim_status": "supported"}
        assert get_last_usage() == {
            "prompt_token_count": 120,
            "candidates_token_count": 30,
            "total_token_count": 150,
        }
        assert len(calls) == 1
        call = calls[0]
        assert call["url"] == "http://localhost:11434/api/chat"
        assert call["timeout"] == 45.0
        assert "Authorization" not in call["headers"]
        payload = call["json"]
        assert payload["model"] == "llama3.2-vision"
        assert payload["stream"] is False
        assert payload["format"] is not schema
        assert payload["format"]["properties"]["risk_flags"]["maxItems"] == len(
            schema["properties"]["risk_flags"]["items"]["enum"]
        )
        assert payload["format"]["properties"]["risk_flags"]["uniqueItems"] is True
        assert payload["keep_alive"] == "5m"
        assert payload["options"] == {
            "temperature": 0,
            "num_predict": 256,
            "repeat_penalty": 1.05,
            "num_ctx": 8192,
        }

    def test_fallback_schema_and_optional_fields_omitted(self, monkeypatch, ollama_env):
        response = _FakeResponse(json_data={"message": {"content": '{"ok": true}'}})
        calls = _install_requests_stub(monkeypatch, response)

        result = call_vlm(_prompt())

        assert result == {"ok": True}
        assert get_last_usage() is None
        payload = calls[0]["json"]
        assert payload["format"] is not RESPONSE_JSON_SCHEMA
        assert "maxItems" not in RESPONSE_JSON_SCHEMA["properties"]["risk_flags"]
        risk_props = payload["format"]["properties"]["risk_flags"]
        quality_props = payload["format"]["properties"]["per_image_observations"][
            "items"
        ]["properties"]["quality_issues"]
        assert risk_props["maxItems"] == len(risk_props["items"]["enum"])
        assert quality_props["maxItems"] == len(quality_props["items"]["enum"])
        assert "keep_alive" not in payload
        assert payload["options"] == {
            "temperature": 0,
            "num_predict": 2048,
            "repeat_penalty": 1.05,
        }

    def test_remote_host_trailing_slash_and_bearer_auth(self, monkeypatch, ollama_env):
        monkeypatch.setenv("OLLAMA_HOST", "https://ollama.example.com/v1/")
        monkeypatch.setenv("OLLAMA_API_KEY", "dummy-ollama-secret")
        response = _FakeResponse(
            json_data={"message": {"content": '{"ok": true}'}, "prompt_eval_count": 10}
        )
        calls = _install_requests_stub(monkeypatch, response)

        call_vlm(_prompt())

        assert calls[0]["url"] == "https://ollama.example.com/v1/api/chat"
        assert calls[0]["headers"]["Authorization"] == "Bearer dummy-ollama-secret"
        assert get_last_usage() == {
            "prompt_token_count": 10,
            "candidates_token_count": None,
            "total_token_count": None,
        }

    def test_image_labels_and_raw_base64_order_preserved(self, monkeypatch, ollama_env):
        raw_1 = b"first-jpeg-bytes"
        raw_2 = b"second-png-bytes"
        b64_1 = base64.b64encode(raw_1).decode("ascii")
        b64_2 = base64.b64encode(raw_2).decode("ascii")
        user_content = [
            {"type": "text", "text": "Header"},
            {"type": "text", "text": "Transcript"},
            {"type": "text", "text": "Image [img_1]:"},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_1}"}},
            {"type": "text", "text": "Image [img_2]:"},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_2}"}},
        ]
        response = _FakeResponse(json_data={"message": {"content": '{"ok": true}'}})
        calls = _install_requests_stub(monkeypatch, response)

        call_vlm(_prompt(user_content=user_content))

        messages = calls[0]["json"]["messages"]
        assert messages == [
            {"role": "system", "content": "system instructions"},
            {"role": "user", "content": "Header\n\nTranscript"},
            {"role": "user", "content": "Image [img_1]:", "images": [b64_1]},
            {"role": "user", "content": "Image [img_2]:", "images": [b64_2]},
        ]
        for msg in messages:
            for img in msg.get("images", []):
                assert not img.startswith("data:")


class TestOllamaErrorsAndSecrets:
    def test_empty_response_raises(self, monkeypatch, ollama_env):
        _install_requests_stub(monkeypatch, _FakeResponse(json_data={"message": {"content": "  "}}))
        with pytest.raises(VLMEmptyResponse):
            call_vlm(_prompt())

    def test_invalid_json_content_raises(self, monkeypatch, ollama_env):
        _install_requests_stub(monkeypatch, _FakeResponse(json_data={"message": {"content": "{bad"}}))
        with pytest.raises(VLMInvalidJSON):
            call_vlm(_prompt())

    def test_invalid_json_envelope_raises(self, monkeypatch, ollama_env):
        _install_requests_stub(
            monkeypatch,
            _FakeResponse(json_error=ValueError("bad json"), text="not json"),
        )
        with pytest.raises(VLMInvalidJSON):
            call_vlm(_prompt())

    def test_non_dict_content_raises(self, monkeypatch, ollama_env):
        _install_requests_stub(monkeypatch, _FakeResponse(json_data={"message": {"content": "[1, 2]"}}))
        with pytest.raises(ValueError):
            call_vlm(_prompt())

    def test_timeout_error_is_clear_and_secret_free(self, monkeypatch, ollama_env):
        monkeypatch.setenv("OLLAMA_API_KEY", "super-secret-token")
        _install_requests_stub(monkeypatch, requests.Timeout("boom super-secret-token"))
        with pytest.raises(TimeoutError) as exc_info:
            call_vlm(_prompt(user_content=[{"type": "text", "text": "private claim text"}]))
        msg = str(exc_info.value)
        assert "timed out" in msg.lower()
        assert "super-secret-token" not in msg
        assert "private claim text" not in msg

    def test_connection_refused_is_clear_and_secret_free(self, monkeypatch, ollama_env):
        monkeypatch.setenv("OLLAMA_API_KEY", "super-secret-token")
        _install_requests_stub(monkeypatch, requests.ConnectionError("refused"))
        with pytest.raises(ConnectionError) as exc_info:
            call_vlm(_prompt())
        msg = str(exc_info.value)
        assert "could not connect" in msg.lower()
        assert "super-secret-token" not in msg

    @pytest.mark.parametrize("status", [401, 403])
    def test_auth_errors_never_leak_key(self, monkeypatch, ollama_env, status):
        monkeypatch.setenv("OLLAMA_API_KEY", "super-secret-token")
        _install_requests_stub(
            monkeypatch,
            _FakeResponse(status_code=status, json_data={"error": "bad key super-secret-token"}),
        )
        with pytest.raises(RuntimeError, match="authentication failed") as exc_info:
            call_vlm(_prompt())
        assert "super-secret-token" not in str(exc_info.value)

    def test_404_error(self, monkeypatch, ollama_env):
        _install_requests_stub(monkeypatch, _FakeResponse(status_code=404))
        with pytest.raises(RuntimeError, match="OLLAMA_HOST and OLLAMA_MODEL"):
            call_vlm(_prompt())

    def test_400_vision_unsupported_error(self, monkeypatch, ollama_env):
        _install_requests_stub(
            monkeypatch,
            _FakeResponse(
                status_code=400,
                json_data={"error": "model does not support images"},
            ),
        )
        with pytest.raises(RuntimeError, match="vision-capable"):
            call_vlm(_prompt())

    def test_400_structured_output_unsupported_error(self, monkeypatch, ollama_env):
        _install_requests_stub(
            monkeypatch,
            _FakeResponse(
                status_code=400,
                json_data={"error": "invalid format json schema"},
            ),
        )
        with pytest.raises(RuntimeError, match="structured output"):
            call_vlm(_prompt())

    @pytest.mark.parametrize("status", [400, 500, 503])
    def test_other_http_errors_include_status_only(self, monkeypatch, ollama_env, status):
        monkeypatch.setenv("OLLAMA_API_KEY", "super-secret-token")
        _install_requests_stub(
            monkeypatch,
            _FakeResponse(status_code=status, text="internal error super-secret-token"),
        )
        with pytest.raises(RuntimeError, match=f"HTTP {status}") as exc_info:
            call_vlm(_prompt())
        assert "super-secret-token" not in str(exc_info.value)

    def test_invalid_host_scheme_raises(self, monkeypatch, ollama_env):
        monkeypatch.setenv("OLLAMA_HOST", "ftp://bad.host:11434")
        with pytest.raises(ValueError, match="http:// or https://"):
            call_vlm(_prompt())

    def test_invalid_timeout_and_num_ctx_raise(self, monkeypatch, ollama_env):
        monkeypatch.setenv("OLLAMA_TIMEOUT", "0")
        with pytest.raises(ValueError, match="OLLAMA_TIMEOUT"):
            call_vlm(_prompt())

        monkeypatch.setenv("OLLAMA_TIMEOUT", "30")
        monkeypatch.setenv("OLLAMA_NUM_CTX", "-1")
        with pytest.raises(ValueError, match="OLLAMA_NUM_CTX"):
            call_vlm(_prompt())

        monkeypatch.delenv("OLLAMA_NUM_CTX", raising=False)
        monkeypatch.setenv("OLLAMA_MAX_IMAGE_DIM", "-10")
        with pytest.raises(ValueError, match="OLLAMA_MAX_IMAGE_DIM"):
            call_vlm(_prompt())

    def test_aborted_done_false_raises_clear_error(self, monkeypatch, ollama_env):
        _install_requests_stub(
            monkeypatch,
            _FakeResponse(
                json_data={
                    "done": False,
                    "done_reason": None,
                    "message": {"role": "assistant", "content": ""},
                }
            ),
        )
        with pytest.raises(VLMEmptyResponse, match="aborted generation prematurely"):
            call_vlm(_prompt())

    def test_oversized_rgba_png_is_resized_to_rgb_jpeg(self, monkeypatch, ollama_env):
        import io
        from PIL import Image

        img = Image.new("RGBA", (2000, 1500), (10, 120, 220, 180))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")

        calls = _install_requests_stub(
            monkeypatch, _FakeResponse(json_data={"message": {"content": '{"ok": true}'}})
        )
        user_content = [
            {"type": "text", "text": "Image [img_1]:"},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
        ]
        call_vlm(_prompt(user_content=user_content))

        sent_b64 = calls[0]["json"]["messages"][1]["images"][0]
        sent_bytes = base64.b64decode(sent_b64)
        with Image.open(io.BytesIO(sent_bytes)) as sent_img:
            assert sent_img.format == "JPEG"
            assert sent_img.mode == "RGB"
            assert max(sent_img.size) == 1024

    def test_max_image_dim_zero_disables_resize(self, monkeypatch, ollama_env):
        import io
        from PIL import Image

        monkeypatch.setenv("OLLAMA_MAX_IMAGE_DIM", "0")
        img = Image.new("RGBA", (1200, 900), (10, 20, 30, 255))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        raw = buf.getvalue()
        b64 = base64.b64encode(raw).decode("ascii")

        calls = _install_requests_stub(
            monkeypatch, _FakeResponse(json_data={"message": {"content": '{"ok": true}'}})
        )
        user_content = [
            {"type": "text", "text": "Image [img_1]:"},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
        ]
        call_vlm(_prompt(user_content=user_content))

        assert calls[0]["json"]["messages"][1]["images"][0] == b64

    def test_repeat_penalty_env_override_and_validation(self, monkeypatch, ollama_env):
        monkeypatch.setenv("OLLAMA_REPEAT_PENALTY", "1.25")
        calls = _install_requests_stub(
            monkeypatch, _FakeResponse(json_data={"message": {"content": '{"ok": true}'}})
        )
        call_vlm(_prompt())
        assert calls[0]["json"]["options"]["repeat_penalty"] == 1.25

        monkeypatch.setenv("OLLAMA_REPEAT_PENALTY", "0")
        with pytest.raises(ValueError, match="OLLAMA_REPEAT_PENALTY"):
            call_vlm(_prompt())

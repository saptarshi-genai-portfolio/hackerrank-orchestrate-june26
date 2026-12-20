import base64
import json
import os
from types import SimpleNamespace

import pytest
from dotenv.main import load_dotenv as real_load_dotenv
from google.genai import types

from code import vlm_client
from code.prompt_builder import RESPONSE_JSON_SCHEMA, SYSTEM_PROMPT, build_response_schema
from code.providers import ollama as ollama_provider
from code.vlm_client import (
    VLMEmptyResponse,
    VLMInvalidJSON,
    call_vlm,
    get_last_usage,
    resolve_provider,
)


def _prompt():
    return {
        "system_prompt": "system instructions",
        "user_content": [{"type": "text", "text": "hello"}],
    }


def _json_keys(value):
    if isinstance(value, dict):
        keys = set()
        for key, nested in value.items():
            keys.add(key)
            keys |= _json_keys(nested)
        return keys
    if isinstance(value, list):
        keys = set()
        for item in value:
            keys |= _json_keys(item)
        return keys
    return set()


def _schema_fields(node):
    if not isinstance(node, dict):
        return set()
    names = set()
    for name, child in node.get("properties", {}).items():
        names.add(name)
        names |= _schema_fields(child)
    names |= _schema_fields(node.get("items"))
    return names


class TestRateLimiter:
    def test_first_call_never_sleeps(self, monkeypatch, genai_stub, fake_clock, sleep_recorder):
        monkeypatch.setenv("LLM_REQUEST_INTERVAL", "6")
        call_vlm(_prompt())
        assert sleep_recorder == []

    def test_second_call_sleeps_interval(
        self, monkeypatch, genai_stub, fake_clock, sleep_recorder
    ):
        monkeypatch.setenv("LLM_REQUEST_INTERVAL", "6")
        call_vlm(_prompt())
        assert sleep_recorder == []
        call_vlm(_prompt())
        assert len(sleep_recorder) == 1
        assert sleep_recorder[0] == pytest.approx(6.0)

    def test_elapsed_interval_does_not_sleep(
        self, monkeypatch, genai_stub, fake_clock, sleep_recorder
    ):
        monkeypatch.setenv("LLM_REQUEST_INTERVAL", "6")
        call_vlm(_prompt())
        fake_clock["now"] += 7.0
        call_vlm(_prompt())
        assert sleep_recorder == []

    def test_interval_zero_never_sleeps(
        self, monkeypatch, genai_stub, fake_clock, sleep_recorder
    ):
        monkeypatch.setenv("LLM_REQUEST_INTERVAL", "0")
        call_vlm(_prompt())
        call_vlm(_prompt())
        assert sleep_recorder == []


class TestCallVlmMapping:
    def test_system_instruction_and_schema_config(self, monkeypatch, genai_stub):
        monkeypatch.setenv("GEMINI_MODEL", "test-model")
        monkeypatch.delenv("GEMINI_THINKING_BUDGET", raising=False)
        schema = build_response_schema("car")
        call_vlm(dict(_prompt(), response_schema=schema))

        kwargs = genai_stub["calls"][0]
        assert kwargs["model"] == "test-model"
        config = kwargs["config"]
        assert config.system_instruction == "system instructions"
        assert config.response_mime_type == "application/json"
        assert config.response_json_schema is schema
        assert config.temperature == 0
        assert config.candidate_count == 1
        assert config.max_output_tokens == 2048
        assert getattr(config, "thinking_config", None) is None

    def test_fallback_to_default_schema_when_key_absent(self, genai_stub):
        call_vlm(_prompt())
        config = genai_stub["calls"][0]["config"]
        assert config.response_json_schema is RESPONSE_JSON_SCHEMA

    def test_max_output_tokens_from_env(self, monkeypatch, genai_stub):
        monkeypatch.setenv("LLM_MAX_OUTPUT_TOKENS", "128")
        call_vlm(_prompt())
        assert genai_stub["calls"][0]["config"].max_output_tokens == 128

    def test_thinking_config_uses_env_for_supported_model(self, monkeypatch, genai_stub):
        monkeypatch.setenv("GEMINI_MODEL", "gemini-2.5-flash")
        monkeypatch.setenv("GEMINI_THINKING_BUDGET", "256")
        call_vlm(_prompt())
        config = genai_stub["calls"][0]["config"]
        assert config.thinking_config is not None
        assert config.thinking_config.thinking_budget == 256

    def test_thinking_config_ignored_for_unsupported_model(self, monkeypatch, genai_stub):
        monkeypatch.setenv("GEMINI_MODEL", "test-model")
        monkeypatch.setenv("GEMINI_THINKING_BUDGET", "256")
        call_vlm(_prompt())
        assert getattr(genai_stub["calls"][0]["config"], "thinking_config", None) is None

    def test_default_model(self, monkeypatch, genai_stub):
        monkeypatch.delenv("GEMINI_MODEL", raising=False)
        call_vlm(_prompt())
        assert genai_stub["calls"][0]["model"] == "gemini-3.1-flash-lite"

    def test_text_blocks_keep_order(self, genai_stub):
        prompt = {
            "system_prompt": "system",
            "user_content": [
                {"type": "text", "text": "first"},
                {"type": "text", "text": "second"},
            ],
        }
        call_vlm(prompt)
        parts = genai_stub["calls"][0]["contents"]
        assert all(isinstance(part, types.Part) for part in parts)
        assert [part.text for part in parts] == ["first", "second"]

    def test_image_data_url_becomes_bytes_part(self, genai_stub):
        raw = b"\x89PNG\r\n\x1a\npayload"
        url = "data:image/png;base64," + base64.b64encode(raw).decode("ascii")
        prompt = {
            "system_prompt": "system",
            "user_content": [{"type": "image_url", "image_url": {"url": url}}],
        }
        call_vlm(prompt)
        part = genai_stub["calls"][0]["contents"][0]
        assert isinstance(part, types.Part)
        assert part.inline_data.mime_type == "image/png"
        assert part.inline_data.data == raw

    def test_mixed_content_order_preserved(self, genai_stub):
        raw = b"jpegbytes"
        url = "data:image/jpeg;base64," + base64.b64encode(raw).decode("ascii")
        prompt = {
            "system_prompt": "system",
            "user_content": [
                {"type": "text", "text": "before"},
                {"type": "image_url", "image_url": {"url": url}},
                {"type": "text", "text": "after"},
            ],
        }
        call_vlm(prompt)
        parts = genai_stub["calls"][0]["contents"]
        assert [part.text for part in parts if part.text is not None] == [
            "before",
            "after",
        ]
        assert parts[1].inline_data.data == raw

    def test_load_env_called_twice_per_request(self, genai_stub, dotenv_calls):
        call_vlm(_prompt())
        assert dotenv_calls == [None, vlm_client._MODULE_ENV_PATH]


class TestTokenUsage:
    def test_last_usage_captured_from_response(self, monkeypatch, genai_stub):
        monkeypatch.setattr(vlm_client, "last_usage", None)
        genai_stub["response"] = SimpleNamespace(
            parsed={"ok": True},
            text=None,
            usage_metadata=SimpleNamespace(
                prompt_token_count=10,
                candidates_token_count=5,
                total_token_count=15,
            ),
        )
        call_vlm(_prompt())

        expected = {
            "prompt_token_count": 10,
            "candidates_token_count": 5,
            "total_token_count": 15,
        }
        assert vlm_client.last_usage == expected
        assert get_last_usage() == expected
        assert get_last_usage() is not vlm_client.last_usage

    def test_last_usage_reset_without_metadata(self, monkeypatch, genai_stub):
        monkeypatch.setattr(vlm_client, "last_usage", {"stale": 1})
        call_vlm(_prompt())
        assert vlm_client.last_usage is None
        assert get_last_usage() is None


class TestResponseParsing:
    def test_parsed_response_preferred(self, genai_stub):
        expected = {"ok": "parsed"}
        genai_stub["response"] = SimpleNamespace(parsed=expected, text="not json")
        assert call_vlm(_prompt()) == expected

    def test_text_json_fallback(self, genai_stub):
        genai_stub["response"] = SimpleNamespace(
            parsed=None, text='{"ok": "from text"}'
        )
        assert call_vlm(_prompt()) == {"ok": "from text"}

    def test_empty_response_raises(self, genai_stub):
        genai_stub["response"] = SimpleNamespace(parsed=None, text="")
        with pytest.raises(VLMEmptyResponse):
            call_vlm(_prompt())
        assert issubclass(VLMEmptyResponse, ValueError)

    def test_invalid_json_raises(self, genai_stub):
        genai_stub["response"] = SimpleNamespace(parsed=None, text="{not json}")
        with pytest.raises(VLMInvalidJSON):
            call_vlm(_prompt())
        assert issubclass(VLMInvalidJSON, ValueError)

    def test_non_dict_result_raises(self, genai_stub):
        genai_stub["response"] = SimpleNamespace(parsed=["not", "a", "dict"], text=None)
        with pytest.raises(ValueError):
            call_vlm(_prompt())


class TestSchemaAlignment:
    def test_schema_fields_match_prompt_example(self):
        marker = "The JSON must match this schema exactly:"
        example_text = SYSTEM_PROMPT.split(marker, 1)[1].strip()
        example = json.loads(example_text)

        assert _schema_fields(RESPONSE_JSON_SCHEMA) == _json_keys(example)


class TestEnvLoading:
    def test_both_env_locations_resolve_without_real_file(self, monkeypatch, tmp_path, write_dotenv):
        root_env = write_dotenv(
            tmp_path / "root" / ".env",
            STEP5_ROOT_MARKER="from-root",
            STEP5_SHARED_MARKER="first",
        )
        shipped_env = write_dotenv(
            tmp_path / "shipped" / ".env",
            STEP5_SHIPPED_MARKER="from-code",
            STEP5_SHARED_MARKER="second",
        )
        for name in (
            "STEP5_ROOT_MARKER",
            "STEP5_SHIPPED_MARKER",
            "STEP5_SHARED_MARKER",
        ):
            monkeypatch.delenv(name, raising=False)

        monkeypatch.chdir(tmp_path / "root")
        monkeypatch.setattr(
            "dotenv.main.find_dotenv", lambda *args, **kwargs: str(root_env)
        )
        monkeypatch.setattr(vlm_client, "load_dotenv", real_load_dotenv)
        monkeypatch.setattr(vlm_client, "_MODULE_ENV_PATH", shipped_env)

        vlm_client._load_env()

        assert os.environ["STEP5_ROOT_MARKER"] == "from-root"
        assert os.environ["STEP5_SHIPPED_MARKER"] == "from-code"
        assert os.environ["STEP5_SHARED_MARKER"] == "first"


class TestProviderSelection:
    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("ollama", "ollama"),
            ("google", "google"),
            ("  OlLaMa  ", "ollama"),
            ("  GOOGLE ", "google"),
            ("", "google"),
            ("   ", "google"),
            (None, "google"),
        ],
    )
    def test_default_provider_resolution(self, monkeypatch, raw, expected):
        if raw is None:
            monkeypatch.delenv("DEFAULT_PROVIDER", raising=False)
        else:
            monkeypatch.setenv("DEFAULT_PROVIDER", raw)
        assert resolve_provider() == expected

    def test_invalid_provider_raises_clear_secret_free_error(self, monkeypatch):
        monkeypatch.setenv("DEFAULT_PROVIDER", "secret-bad-provider")
        with pytest.raises(ValueError, match="google, ollama") as exc_info:
            call_vlm(_prompt())
        assert "secret-bad-provider" not in str(exc_info.value)

    def test_per_call_override_wins_over_env(self, monkeypatch, genai_stub):
        monkeypatch.setenv("DEFAULT_PROVIDER", "google")
        monkeypatch.setenv("OLLAMA_MODEL", "llama3.2-vision")
        ollama_calls = []

        def fake_post(url, json=None, headers=None, timeout=None):
            ollama_calls.append(url)
            return SimpleNamespace(
                status_code=200,
                json=lambda: {"message": {"content": '{"via": "ollama"}'}},
                text="",
            )

        monkeypatch.setattr(ollama_provider.requests, "post", fake_post)

        assert call_vlm(_prompt(), provider="ollama") == {"via": "ollama"}
        assert len(ollama_calls) == 1
        assert genai_stub["calls"] == []

        monkeypatch.setenv("DEFAULT_PROVIDER", "ollama")
        assert call_vlm(_prompt(), provider="google") == {"ok": True}
        assert len(genai_stub["calls"]) == 1

    def test_blank_ollama_model_fails_only_on_ollama_path(self, monkeypatch, genai_stub):
        monkeypatch.delenv("OLLAMA_MODEL", raising=False)
        monkeypatch.setenv("DEFAULT_PROVIDER", "google")
        assert call_vlm(_prompt()) == {"ok": True}

        monkeypatch.setenv("DEFAULT_PROVIDER", "ollama")
        with pytest.raises(ValueError, match="OLLAMA_MODEL"):
            call_vlm(_prompt())

    def test_blank_gemini_key_fails_only_on_google_path(self, monkeypatch):
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        monkeypatch.setenv("DEFAULT_PROVIDER", "ollama")
        monkeypatch.setenv("OLLAMA_MODEL", "llama3.2-vision")
        monkeypatch.setattr(
            ollama_provider.requests,
            "post",
            lambda *a, **kw: SimpleNamespace(
                status_code=200,
                json=lambda: {"message": {"content": '{"via": "ollama"}'}},
                text="",
            ),
        )
        assert call_vlm(_prompt()) == {"via": "ollama"}

        monkeypatch.setenv("DEFAULT_PROVIDER", "google")
        with pytest.raises(ValueError, match="GEMINI_API_KEY"):
            call_vlm(_prompt())

    def test_request_interval_default_is_shared_for_local_ollama(
        self, monkeypatch, fake_clock, sleep_recorder
    ):
        monkeypatch.delenv("LLM_REQUEST_INTERVAL", raising=False)
        monkeypatch.setenv("DEFAULT_PROVIDER", "ollama")
        monkeypatch.setenv("OLLAMA_MODEL", "llama3.2-vision")
        monkeypatch.setattr(
            ollama_provider.requests,
            "post",
            lambda *a, **kw: SimpleNamespace(
                status_code=200,
                json=lambda: {"message": {"content": '{"ok": true}'}},
                text="",
            ),
        )
        call_vlm(_prompt())
        call_vlm(_prompt())
        assert len(sleep_recorder) == 1
        assert sleep_recorder[0] == pytest.approx(6.0)


class TestGoogleImageNormalization:
    def test_oversized_rgba_png_is_resized_to_rgb_jpeg(self, genai_stub):
        import io
        from PIL import Image

        img = Image.new("RGBA", (2000, 1500), (10, 120, 220, 180))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
        prompt = {
            "system_prompt": "system",
            "user_content": [{"type": "image_url", "image_url": {"url": url}}],
        }

        call_vlm(prompt)
        part = genai_stub["calls"][0]["contents"][0]
        assert part.inline_data.mime_type == "image/jpeg"
        with Image.open(io.BytesIO(part.inline_data.data)) as sent_img:
            assert sent_img.format == "JPEG"
            assert sent_img.mode == "RGB"
            assert max(sent_img.size) == 1024

    def test_mislabeled_webp_gets_detected_mime_type(self, genai_stub):
        import io
        from PIL import Image

        img = Image.new("RGB", (600, 400), (50, 100, 150))
        buf = io.BytesIO()
        img.save(buf, format="WEBP")
        # Claim JPEG in data URL; normalizer should detect actual WEBP magic bytes.
        url = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
        prompt = {
            "system_prompt": "system",
            "user_content": [{"type": "image_url", "image_url": {"url": url}}],
        }

        call_vlm(prompt)
        part = genai_stub["calls"][0]["contents"][0]
        assert part.inline_data.mime_type == "image/webp"

    def test_gemini_max_image_dim_zero_and_validation(self, monkeypatch, genai_stub):
        import io
        from PIL import Image

        img = Image.new("RGBA", (1200, 900), (10, 20, 30, 255))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        raw = buf.getvalue()
        url = "data:image/png;base64," + base64.b64encode(raw).decode("ascii")
        prompt = {
            "system_prompt": "system",
            "user_content": [{"type": "image_url", "image_url": {"url": url}}],
        }

        monkeypatch.setenv("GEMINI_MAX_IMAGE_DIM", "0")
        call_vlm(prompt)
        part = genai_stub["calls"][0]["contents"][0]
        assert part.inline_data.data == raw
        assert part.inline_data.mime_type == "image/png"

        monkeypatch.setenv("GEMINI_MAX_IMAGE_DIM", "-5")
        with pytest.raises(ValueError, match="GEMINI_MAX_IMAGE_DIM"):
            call_vlm(prompt)

    def test_thinking_model_without_budget_gets_output_headroom(self, monkeypatch, genai_stub):
        monkeypatch.setenv("GEMINI_MODEL", "gemini-3.8-flash")
        monkeypatch.delenv("GEMINI_THINKING_BUDGET", raising=False)
        monkeypatch.delenv("LLM_MAX_OUTPUT_TOKENS", raising=False)
        call_vlm(_prompt())
        assert genai_stub["calls"][0]["config"].max_output_tokens == 8192

    def test_invalid_json_reports_finish_reason_and_thoughts_tokens(self, monkeypatch, genai_stub):
        monkeypatch.setenv("GEMINI_MODEL", "gemini-3.8-flash")
        genai_stub["response"] = SimpleNamespace(
            parsed=None,
            text='{"per_image_observations": [{"quality_issues',
            candidates=[SimpleNamespace(finish_reason="MAX_TOKENS")],
            usage_metadata=SimpleNamespace(
                prompt_token_count=3076,
                candidates_token_count=72,
                thoughts_token_count=1962,
                total_token_count=5110,
            ),
        )
        with pytest.raises(VLMInvalidJSON) as exc_info:
            call_vlm(_prompt())
        msg = str(exc_info.value)
        assert "MAX_TOKENS" in msg
        assert "thoughts_tokens=1962" in msg
        assert "max_output_tokens=8192" in msg

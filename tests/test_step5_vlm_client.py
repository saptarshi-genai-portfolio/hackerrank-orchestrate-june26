import base64
import json
import os
from types import SimpleNamespace

import pytest
from dotenv.main import load_dotenv as real_load_dotenv
from google.genai import types

from code import vlm_client
from code.prompt_builder import RESPONSE_JSON_SCHEMA, SYSTEM_PROMPT
from code.vlm_client import call_vlm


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
        call_vlm(_prompt())

        kwargs = genai_stub["calls"][0]
        assert kwargs["model"] == "test-model"
        config = kwargs["config"]
        assert config.system_instruction == "system instructions"
        assert config.response_mime_type == "application/json"
        assert config.response_json_schema is RESPONSE_JSON_SCHEMA

    def test_default_model(self, monkeypatch, genai_stub):
        monkeypatch.delenv("GEMINI_MODEL", raising=False)
        call_vlm(_prompt())
        assert genai_stub["calls"][0]["model"] == "gemini-3.5-flash-lite"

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
        with pytest.raises(ValueError):
            call_vlm(_prompt())

    def test_invalid_json_raises(self, genai_stub):
        genai_stub["response"] = SimpleNamespace(parsed=None, text="{not json}")
        with pytest.raises(ValueError):
            call_vlm(_prompt())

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

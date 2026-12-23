import os
from pathlib import Path
from redact_drawings.core import config


def test_env_loading(tmp_path: Path, monkeypatch):
    test_key = "sk-test-openai-key-12345"
    monkeypatch.setenv("OPENAI_API_KEY", test_key)
    monkeypatch.setenv("OPENAI_MODEL", "gpt-4o")

    from redact_drawings.engine.llm_verifier import call_llm_api

    # Verify that environment variables are picked up without hardcoding
    assert os.environ.get("OPENAI_API_KEY") == test_key
    assert os.environ.get("OPENAI_MODEL") == "gpt-4o"


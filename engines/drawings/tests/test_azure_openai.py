import os
from unittest.mock import patch, MagicMock
from redact_drawings.engine.llm_verifier import call_llm_api


def test_azure_openai_client_dispatch(monkeypatch):
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://oai-dd-aiml-oes-docclassifier.openai.azure.com/")
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "dummy-subscription-key-123")
    monkeypatch.setenv("AZURE_OPENAI_API_VERSION", "2024-12-01-preview")
    monkeypatch.setenv("AZURE_OPENAI_DEPLOYMENT", "gpt-4o")

    # Mock AzureOpenAI class from openai
    with patch("openai.AzureOpenAI") as mock_azure_cls:
        mock_client = MagicMock()
        mock_azure_cls.return_value = mock_client

        mock_resp = MagicMock()
        mock_resp.choices = [MagicMock(message=MagicMock(content='{"verdicts": []}'))]
        mock_client.chat.completions.create.return_value = mock_resp

        result = call_llm_api("[]")

        # Verify AzureOpenAI was instantiated with exact user parameters
        mock_azure_cls.assert_called_once_with(
            api_version="2024-12-01-preview",
            azure_endpoint="https://oai-dd-aiml-oes-docclassifier.openai.azure.com/",
            api_key="dummy-subscription-key-123",
            timeout=45,
        )

        # Verify chat.completions.create was called with deployment model
        mock_client.chat.completions.create.assert_called_once()
        call_kwargs = mock_client.chat.completions.create.call_args[1]
        assert call_kwargs["model"] == "gpt-4o"
        assert result == '{"verdicts": []}'


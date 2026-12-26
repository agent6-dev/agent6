"""Connection settings offered by name, copied into ordinary provider entries."""

from __future__ import annotations

PROVIDER_TEMPLATES: dict[str, dict[str, str | list[str]]] = {
    "ant": {
        "backend": "anthropic",
        "auth_style": "bearer",
        "token_command": ["ant", "auth", "print-credentials", "--access-token"],
    },
    "anthropic": {"backend": "anthropic"},
    "bedrock-claude": {
        "backend": "anthropic",
        "base_url": "https://bedrock-runtime.{region}.amazonaws.com/anthropic/v1",
        "api_key_env": "AWS_BEARER_TOKEN_BEDROCK",
    },
    "bedrock-openai": {
        "backend": "openai",
        "base_url": "https://bedrock-runtime.{region}.amazonaws.com/openai/v1",
        "api_key_env": "AWS_BEARER_TOKEN_BEDROCK",
    },
    "chatgpt": {"backend": "chatgpt"},
    "claude": {"backend": "claude_code"},
    "ollama": {"backend": "openai", "base_url": "http://localhost:11434/v1"},
    "openai": {"backend": "responses", "base_url": "https://api.openai.com/v1"},
    "openrouter": {"backend": "openai", "base_url": "https://openrouter.ai/api/v1"},
}

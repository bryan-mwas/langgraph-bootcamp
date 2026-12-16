from __future__ import annotations

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

import httpx
from langchain.chat_models import init_chat_model
from langchain_core.language_models.chat_models import BaseChatModel
from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class AzureEndpointConfig(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="AZURE_OPENAI_",  # reads AZURE_OPENAI_BASE_URL, etc.
        env_file=".env",  # optional; ignored if file doesn't exist
        extra="ignore",  # ignore unrelated env vars in .env
        frozen=True,  # immutable after creation
    )

    base_url: str = Field(min_length=1)
    api_key: SecretStr = Field(min_length=1)
    model: str = "gpt-5-nano-2025-08-07"
    api_version: str = "2025-04-01-preview"
    client_app: str = "langgraph-bootcamp"
    verify_ssl: bool = True
    timeout_s: float = 30.0


@asynccontextmanager
async def managed_chat_model(cfg: AzureEndpointConfig) -> AsyncGenerator[BaseChatModel]:
    """Yield a BaseChatModel and deterministically close both httpx pools on exit."""
    with httpx.Client(verify=cfg.verify_ssl, timeout=cfg.timeout_s) as sync_client:
        async with httpx.AsyncClient(verify=cfg.verify_ssl, timeout=cfg.timeout_s) as async_client:
            model = init_chat_model(
                model=cfg.model,
                model_provider="openai",
                base_url=cfg.base_url,
                api_key=cfg.api_key.get_secret_value(),
                default_query={"api-version": cfg.api_version},
                default_headers={"X-Client-App": cfg.client_app},
                http_client=sync_client,
                http_async_client=async_client,
            )
            yield model

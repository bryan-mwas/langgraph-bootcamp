from __future__ import annotations

import asyncio
import os
from dataclasses import dataclass

import httpx
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

load_dotenv()


@dataclass(frozen=True, slots=True)
class AzureEndpointConfig:
    base_url: str
    model: str
    api_version: str
    api_key: str
    custom_headers: dict[str, str]
    verify_ssl: bool = True
    timeout_s: float = 30.0


def build_chat_model(cfg: AzureEndpointConfig) -> BaseChatModel:
    """Return a provider-agnostic BaseChatModel backed by custom Azure Deployment."""
    # init_chat_model dynamically loads ChatOpenAI via model_provider="openai"
    # and forwards all the provide kwargs verbatim
    return init_chat_model(
        model=cfg.model,
        model_provider="openai",
        base_url=cfg.base_url,
        api_key=cfg.api_key,
        default_query={"api-version": cfg.api_version},
        default_headers=cfg.custom_headers,
        http_client=httpx.Client(verify=cfg.verify_ssl, timeout=cfg.timeout_s),
        http_async_client=httpx.AsyncClient(verify=cfg.verify_ssl, timeout=cfg.timeout_s),
    )


async def main() -> None:
    cfg = AzureEndpointConfig(
        base_url=os.getenv("AZURE_OPENAI_BASE_URL", ""),
        model=os.getenv("AZURE_OPENAI_MODEL", "gpt-5-nano-2025-08-07"),
        api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2025-04-01-preview"),
        api_key=os.getenv("AZURE_OPENAI_API_KEY", ""),
        custom_headers={"X-Client-App": "langgraph-bootcamp"},
    )
    model: BaseChatModel = build_chat_model(cfg)

    messages = [
        SystemMessage(content="Answer in one concise technical sentence."),
        HumanMessage(content="What is the difference between a DAG and an FSM?"),
    ]

    response: AIMessage = await model.ainvoke(messages)
    print("Content:", response.content)
    print("Usage: ", response.usage_metadata)


if __name__ == "__main__":
    asyncio.run(main())

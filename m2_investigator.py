import asyncio
from typing import Literal

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, Field

from llm_factory import AzureEndpointConfig, managed_chat_model


@tool
def get_service_owner(service_name: str) -> str:
    """Return the owning team and Slack Channel for an internal microservice"""
    owners = {
        "payments-api": "Team Ledger (#oncall-payments)",
        "auth-gateway": "Team Identity (#oncall-payments)",
    }

    return owners.get(service_name, f"Unknown service: {service_name}")


class IncidentSummary(BaseModel):
    severity: Literal["sev1", "sev2", "sev3"] = Field(description="Incident severity tier")
    owner: str = Field(description="Owning team and channel from tool lookup")
    one_line_summary: str = Field(description="Concise technical summary")


async def stream_and_accumulate(
    model: BaseChatModel, messages: list[BaseMessage]
) -> AIMessageChunk:
    """Stream chunks and fold them into a single complete AIMessageChunk."""
    accumulated: AIMessageChunk | None = None
    async for chunk in model.astream(messages):
        if isinstance(chunk.content, str) and chunk.content:
            print(chunk.content, end="", flush=True)
        accumulated = chunk if accumulated is None else accumulated + chunk
    assert accumulated is not None
    return accumulated


async def main() -> None:
    cfg = AzureEndpointConfig()  # type: ignore[reportCallIssue]
    tools: list[BaseTool] = [get_service_owner]
    tools_by_name: dict[str, BaseTool] = {t.name: t for t in tools}

    async with managed_chat_model(cfg) as model:
        # bind_tools returns a new Runnable - does NOT mutate the model
        model_with_tools = model.bind_tools(tools)

        messages = [
            SystemMessage(content="Lookup service ownership before summarizing."),
            HumanMessage(content="500 spike on payments-api since 09:15 UTC."),
        ]

        # Step A: Stream modelresponse (may emit tool_calls instead of text)
        ai_chunk = await stream_and_accumulate(model_with_tools, messages)  # type: ignore
        messages.append(ai_chunk)

        # Step B: Execute any requested toolsand append matching ToolMessages
        for tc in ai_chunk.tool_calls:
            tool_fn = tools_by_name[tc["name"]]
            result = await tool_fn.ainvoke(tc["args"])
            messages.append(ToolMessage(content=str(result), tool_call_id=tc["id"]))

        # Step C: Force a typed Pydantic output while keeping raw AIMessage metadata
        structured_model = model.with_structured_output(IncidentSummary, include_raw=True)
        out = await structured_model.ainvoke(messages)

        parsed: IncidentSummary = out["parsed"]  # type: ignore
        raw: AIMessage = out["raw"]  # type: ignore
        print("\nParsed:", parsed.model_dump())
        print("Usage: ", raw.usage_metadata)


if __name__ == "__main__":
    asyncio.run(main())

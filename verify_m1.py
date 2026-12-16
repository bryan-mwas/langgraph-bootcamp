import asyncio

from langchain_core.messages import HumanMessage, SystemMessage

from llm_factory import AzureEndpointConfig, managed_chat_model


async def main() -> None:
    cfg = AzureEndpointConfig()  # type: ignore[reportCallIssue]

    messages = [
        SystemMessage(content="Answer in one concise technical sentence."),
        HumanMessage(content="What is the difference between a DAG and an FSM?"),
    ]

    async with managed_chat_model(cfg) as model:
        async_resp = await model.ainvoke(messages)
        print("Content:", async_resp.content)
        print("Usage: ", async_resp.usage_metadata)


if __name__ == "__main__":
    asyncio.run(main())

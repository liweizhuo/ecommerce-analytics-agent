"""Public, read-only Hugging Face MCP connection. No credentials or local data."""

import asyncio
from contextlib import asynccontextmanager
from datetime import timedelta

from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client

ENDPOINT = "https://huggingface.co/mcp"
ALLOWED = {"hub_repo_search", "hub_repo_details"}


@asynccontextmanager
async def connect_hf():
    async with streamablehttp_client(ENDPOINT, timeout=timedelta(seconds=20)) as (read, write, _):
        async with ClientSession(read, write, read_timeout_seconds=timedelta(seconds=20)) as session:
            await session.initialize()
            yield session


async def hf_tools(session):
    result = await session.list_tools()
    return [
        {
            "type": "function",
            "function": {"name": t.name, "description": t.description or "", "parameters": t.inputSchema},
        }
        for t in result.tools
        if t.name in ALLOWED
    ]


async def hf_call(session, name, args):
    if name not in ALLOWED:
        raise ValueError("未开放该外部工具。")
    args = dict(args)
    if name == "hub_repo_search":
        args["limit"] = min(max(int(args.get("limit", 3)), 1), 5)
    if name == "hub_repo_details":
        args["repo_ids"] = args["repo_ids"][:3]
        args["operations"] = ["overview"]
    result = await asyncio.wait_for(session.call_tool(name, args), timeout=25)
    if result.isError:
        raise ValueError("Hugging Face 查询失败。")
    text = "\n".join(x.text for x in result.content if hasattr(x, "text"))
    return {
        "source": "Hugging Face public MCP",
        "tool": name,
        "rows": [{"text": text[:3500]}],
        "truncated": len(text) > 3500,
        "resource_only": True,
    }

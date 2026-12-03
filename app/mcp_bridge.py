"""Real MCP stdio client, scoped argument injection and protocol trace."""

import json
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

from execution_limits import current_profile
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

ROOT = Path(__file__).resolve().parents[1]


@asynccontextmanager
async def connect():
    env = {k: v for k, v in os.environ.items() if k not in ["LLM_API_KEY", "DASHSCOPE_API_KEY", "OPENAI_API_KEY"]}
    env["PYTHONIOENCODING"] = "utf-8"
    params = StdioServerParameters(
        command=sys.executable, args=["-X", "utf8", str(ROOT / "app/mcp_data_server.py")], cwd=str(ROOT), env=env
    )
    log_dir = Path(os.environ.get("OLIST_MCP_LOG_DIR", ROOT / "logs"))
    log_dir.mkdir(parents=True, exist_ok=True)
    with (log_dir / "mcp_server.stderr.log").open("a", encoding="utf-8") as errors:
        async with stdio_client(params, errlog=errors) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                yield session


async def _call_raw(session, name, arguments, scope):
    if "execution_profile" in arguments:
        raise ValueError("执行档位由宿主决定，模型不能提升档位。")
    if "scope" in arguments:
        raise ValueError("范围由客户端绑定，模型不能覆盖内部scope参数。")
    payload = dict(arguments, scope=scope)
    if name in {"readonly_sql", "describe_data"}:
        payload["execution_profile"] = current_profile()
    result = await session.call_tool(name, payload)
    if result.isError:
        raise ValueError("MCP工具执行失败：" + " ".join(x.text for x in result.content if hasattr(x, "text"))[:350])
    data = getattr(result, "structuredContent", None)
    if data is None:
        data = json.loads(next(x.text for x in result.content if hasattr(x, "text")))
    if name not in {"describe_data", "change_context"} and isinstance(data, dict):
        from data_contracts import describe_result

        data = dict(data, data_contract=describe_result(name, arguments, data, scope))
    return data


async def model_tools(session):
    result = await session.list_tools()
    out = []
    for tool in result.tools:
        schema = dict(tool.inputSchema)
        schema["properties"] = {
            k: v for k, v in schema.get("properties", {}).items() if k not in {"scope", "execution_profile"}
        }
        schema["required"] = [k for k in schema.get("required", []) if k not in {"scope", "execution_profile"}]
        schema["additionalProperties"] = False
        out.append(
            {
                "type": "function",
                "function": {"name": tool.name, "description": tool.description or "", "parameters": schema},
            }
        )
    return out


async def call(session, name, arguments, scope):
    """通过 LangChain 工具适配执行，保留原 MCP 权限检查与结构化返回。"""
    from framework_runtime import mcp_tool

    if "scope" in arguments or "execution_profile" in arguments:
        raise ValueError("范围和执行档位由宿主绑定。")
    schema = {"type": "object", "properties": {}, "additionalProperties": True}
    # Real schemas are discovered by model_tools; transport validation remains in the
    # MCP server. This execution wrapper must not impose a second, narrower schema.
    tool = mcp_tool(session, name, schema, name, scope, _call_raw)
    from langsmith.run_helpers import tracing_context

    with tracing_context(enabled=False):
        return await tool.ainvoke(arguments)

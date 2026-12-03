import asyncio
import json
import sys
from contextlib import asynccontextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import specialist_agents
from test_unified_mcp import SCOPE, Response, kwargs
from unified_agent import new_state, run


class DelegatingAPI:
    def __init__(self, hub=False):
        self.calls = []
        self.hub = hub

    def __call__(self, url, **kw):
        payload = kw["json"]
        self.calls.append(payload)
        ctx = json.loads(payload["messages"][1]["content"])
        if "task" in ctx:
            if not ctx["observations"]:
                name = "hub_repo_search" if self.hub else "analyze_data"
                args = (
                    {"query": "portuguese sentiment", "repo_types": ["model"], "limit": 3}
                    if self.hub
                    else {"kind": "summary"}
                )
                msg = {"tool_calls": [{"function": {"name": name, "arguments": json.dumps(args)}}]}
            elif "required_evidence" in ctx:
                msg = {
                    "tool_calls": [
                        {
                            "function": {
                                "name": "complete_task",
                                "arguments": json.dumps(
                                    {
                                        "artifact_ids": list(ctx["observations"]),
                                        "summary": "已取得实际查询结果。",
                                        "open_questions": [],
                                    }
                                ),
                            }
                        }
                    ]
                }
            else:
                msg = {"content": "已取得实际查询结果。"}
        elif not ctx["observations"]:
            name = "delegate_hub_agent" if self.hub else "delegate_data_agent"
            msg = {
                "tool_calls": [
                    {
                        "function": {
                            "name": name,
                            "arguments": json.dumps({"task": "查找葡语情感模型" if self.hub else "统计当前订单总数"}),
                        }
                    }
                ]
            }
        else:
            msg = {"content": "找到可参考的模型。[T1]" if self.hub else "订单总数2792单。[T1]"}
        return Response(msg)


def test_supervisor_data_agent_real_mcp(tmp_path):
    api = DelegatingAPI()
    r, s = asyncio.run(run("订单总数", new_state(SCOPE), **kwargs(tmp_path, api)))
    assert r["status"] == "complete", r
    assert r["trace"][0]["agent"] == "经营与统计 Agent"
    assert r["trace"][0]["substeps"][0]["transport"] == "mcp-stdio"
    assert s["last_observation"]["rows"][0]["orders"] == 2792
    assert len(api.calls) == 4
    assert all(c["messages"][0]["content"] for c in api.calls)


def test_hub_agent_isolated_and_preserves_ranking(tmp_path, monkeypatch):
    seen = []

    @asynccontextmanager
    async def connection():
        yield object()

    async def tool_list(session):
        return [
            {
                "type": "function",
                "function": {"name": "hub_repo_search", "parameters": {"type": "object", "properties": {}}},
            }
        ]

    async def remote_call(session, name, args):
        seen.append(args)
        return {"source": "Hugging Face public MCP", "rows": [{"text": "model/test https://huggingface.co/model/test"}]}

    monkeypatch.setattr(specialist_agents, "connect_hf", connection)
    monkeypatch.setattr(specialist_agents, "hf_tools", tool_list)
    monkeypatch.setattr(specialist_agents, "hf_call", remote_call)
    api = DelegatingAPI(True)
    state = new_state(SCOPE)
    state["last_observation"] = {"rows": [{"group": "a" * 32}]}
    r, s = asyncio.run(run("查找葡语情感模型", state, **kwargs(tmp_path, api)))
    assert r["status"] == "complete", r
    assert r["trace"][0]["substeps"][0]["transport"] == "mcp-streamable-http"
    assert s["last_observation"] == state["last_observation"]
    assert seen and "scope" not in seen[0]
    worker = json.loads(api.calls[1]["messages"][1]["content"])
    assert "scope" not in worker and "seller_id" not in worker and "business" not in worker


def test_plain_text_worker_request_not_forced_json(tmp_path):
    from llm_runtime import GuardedClient, Settings, UsageStore, read_policy

    captured = []

    def transport(url, **kw):
        captured.append(kw["json"])
        return Response({"content": "已完成"})

    store = UsageStore(tmp_path / "plain.sqlite")
    client = GuardedClient(
        Settings("fake", "https://dashscope.aliyuncs.com/compatible-mode/v1", "qwen-plus"),
        read_policy(),
        store,
        transport,
    )
    client.call([{"role": "user", "content": "归纳评论"}], store.job("plain"), "answer", auto_tools=True)
    assert "response_format" not in captured[0]
    client.call([{"role": "user", "content": "返回JSON"}], store.job("json"), "answer")
    assert captured[1]["response_format"] == {"type": "json_object"}


def test_partial_worker_preserves_tool_evidence():
    from llm_runtime import BudgetError
    from mcp_bridge import connect, model_tools

    class Client:
        n = 0

        def call(self, *args, **kw):
            self.n += 1
            if self.n > 1:
                raise BudgetError("预算已用尽")
            return {
                "choices": [
                    {
                        "message": {
                            "tool_calls": [{"function": {"name": "analyze_data", "arguments": '{"kind":"summary"}'}}]
                        }
                    }
                ]
            }

    async def check():
        async with connect() as session:
            return await specialist_agents.execute(
                "delegate_data_agent",
                "统计订单",
                session=session,
                local_tools=await model_tools(session),
                scope=SCOPE,
                seller_id="",
                client=Client(),
                job="fake",
                business={},
            )

    result = asyncio.run(check())
    assert result["partial"] and result["observations"][0]["rows"][0]["orders"] == 2792

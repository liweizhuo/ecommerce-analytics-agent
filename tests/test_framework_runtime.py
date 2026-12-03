"""框架迁移合同：真实图调度与工具适配，模型只使用离线替身。"""

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))


def test_graph_waits_for_dependencies_and_merges_parallel_results():
    from framework_runtime import build_task_graph

    async def check():
        started = set()
        both = asyncio.Event()

        async def execute(node, state):
            if node["id"] in {"a", "b"}:
                started.add(node["id"])
                if len(started) == 2:
                    both.set()
                await asyncio.wait_for(both.wait(), 3)
            else:
                assert set(state["nodes"]) == {"a", "b"}
            return {"status": "completed", "artifacts": {"A1": {"value": node["id"]}}}

        graph = build_task_graph(
            [
                {"id": "a", "depends_on": []},
                {"id": "b", "depends_on": []},
                {"id": "c", "depends_on": ["a", "b"]},
            ],
            execute,
        )
        assert len(graph.get_graph().nodes) >= 5
        result = await graph.ainvoke({"nodes": {}, "events": []})
        assert set(result["nodes"]) == {"a", "b", "c"}

    asyncio.run(check())


def test_langchain_model_preserves_wire_response_and_shared_budget_job():
    from framework_runtime import invoke_model

    seen = []
    raw = {
        "choices": [{"message": {"content": "", "tool_calls": [{"function": {"name": "lookup", "arguments": "{}"}}]}}],
        "usage": {"total_tokens": 17},
    }

    class Client:
        def call(self, messages, job, phase, tools=None, **kwargs):
            seen.append((messages, job, phase, tools, kwargs))
            return raw

    messages = [{"role": "system", "content": "only current evidence"}, {"role": "user", "content": "lookup"}]
    tools = [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}]
    assert invoke_model(Client(), messages, "shared-job", "answer", tools, auto_tools=True) == raw
    assert seen == [(messages, "shared-job", "answer", tools, {"auto_tools": True})]


def test_langchain_tool_keeps_host_scope_and_structured_result():
    from framework_runtime import mcp_tool

    calls = []

    async def execute(session, name, args, scope):
        calls.append((name, args, scope))
        return {"rows": [{"orders": 12}], "scope": scope}

    tool = mcp_tool(
        object(),
        "lookup",
        {
            "type": "object",
            "properties": {"metric": {"type": "string"}},
            "required": ["metric"],
            "additionalProperties": False,
        },
        "Business lookup",
        {"category": "all"},
        execute,
    )
    result = asyncio.run(tool.ainvoke({"metric": "orders"}))
    assert result["rows"][0]["orders"] == 12
    assert calls == [("lookup", {"metric": "orders"}, {"category": "all"})]


def test_failed_graph_branch_does_not_erase_successful_branch():
    from framework_runtime import build_task_graph

    async def execute(node, state):
        if node["id"] == "bad":
            raise ValueError("offline failure")
        return {"status": "completed", "artifacts": {"A1": {"value": 12}}}

    graph = build_task_graph([{"id": "bad", "depends_on": []}, {"id": "ok", "depends_on": []}], execute)
    result = asyncio.run(graph.ainvoke({"nodes": {}, "events": []}))
    assert result["nodes"]["bad"]["status"] == "failed"
    assert result["nodes"]["ok"]["artifacts"]


def test_turn_graph_routes_direct_and_investigation_without_calling_both():
    from framework_runtime import build_turn_graph

    async def check(route):
        seen = []

        async def prepare(state):
            return {"route": route}

        async def direct(state):
            seen.append("direct")
            return {"response": {"answer": "local"}}

        async def investigate(state):
            seen.append("investigate")
            return {"response": {"answer": "analysis"}}

        graph = build_turn_graph(prepare, direct, investigate)
        result = await graph.ainvoke({"conversation": {}, "steps": []})
        assert seen == ([] if route == "clarify" else [route])
        assert result["steps"] == ["prepare", *seen, "finish"]

    for route in ["direct", "investigate", "clarify"]:
        asyncio.run(check(route))


def test_langchain_model_exposes_standard_tool_calls():
    from framework_runtime import BudgetedChatModel

    class Client:
        def call(self, messages, job, phase, tools=None, **kwargs):
            assert tools[0]["function"]["name"] == "lookup"
            return {
                "choices": [
                    {
                        "message": {
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call1",
                                    "type": "function",
                                    "function": {"name": "lookup", "arguments": '{"metric":"orders"}'},
                                }
                            ],
                        }
                    }
                ]
            }

    model = BudgetedChatModel(client=Client(), job="offline")
    result = model.bind_tools(
        [
            {
                "type": "function",
                "function": {
                    "name": "lookup",
                    "description": "lookup",
                    "parameters": {"type": "object", "properties": {"metric": {"type": "string"}}},
                },
            }
        ]
    ).invoke("lookup")
    assert result.tool_calls[0]["args"] == {"metric": "orders"}


def test_turn_graph_request_state_is_not_shared_between_invocations():
    from framework_runtime import build_turn_graph

    async def prepare(state):
        return {"route": "investigate"}

    async def investigate(state):
        return {"response": {"answer": state["conversation"]["id"]}}

    graph = build_turn_graph(prepare, investigate, investigate)

    async def check():
        first, second = await asyncio.gather(
            graph.ainvoke({"conversation": {"id": "a"}, "steps": []}),
            graph.ainvoke({"conversation": {"id": "b"}, "steps": []}),
        )
        assert first["response"]["answer"] == "a"
        assert second["response"]["answer"] == "b"
        assert len(first["steps"]) == len(second["steps"]) == 3

    asyncio.run(check())

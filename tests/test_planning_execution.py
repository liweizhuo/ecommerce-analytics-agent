"""Planning, dispatch and finish are verified through the real request entry."""

import asyncio
import copy
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "app"), str(ROOT / "scripts")]
from assistant_context import build_model_context, new_state
from conversation_context import apply_plan, planning_tool
from llm_runtime import BudgetError, Settings, UsageStore, read_policy
from test_evidence_trust import Decisions as BaseDecisions
from test_evidence_trust import local_tools as local_tools
from test_evidence_trust import tool
from unified_agent import run

SCOPE = {"start": "2016-09-04", "end": "2018-10-17", "state": "全部", "category": "全部", "min_orders": 100}
GRAPH = {
    "nodes": [
        {
            "id": "overview",
            "agent": "supply",
            "objective": "调查真实商家集合",
            "depends_on": [],
            "capabilities": ["metrics"],
            "evidence": ["summary"],
        }
    ]
}


class Decisions(BaseDecisions):
    def call(self, *args, **kwargs):
        try:
            return super().call(*args, **kwargs)
        except StopIteration as exc:
            raise ValueError("Offline scripted responses exhausted") from exc


def ranked():
    state = new_state(SCOPE)
    state["entity_context"] = {
        "scope": SCOPE,
        "objects": [
            {"ref": "rank:1", "entity_type": "seller", "entity_id": "a" * 32, "seller_id": "a" * 32},
            {"ref": "rank:2", "entity_type": "seller", "entity_id": "b" * 32, "seller_id": "b" * 32},
        ],
        "focused_ref": None,
    }
    return state


def plan(**extra):
    return dict(
        kind="performance",
        target_ref="all",
        reason="调查整组对象",
        execution="investigation",
        investigation=copy.deepcopy(GRAPH),
        **extra,
    )


def invoke(tmp_path, model, state=None, policy=None):
    return asyncio.run(
        run(
            "分析这些商家",
            state or ranked(),
            settings=Settings("offline", "https://offline.invalid", "offline"),
            client=model,
            store=UsageStore(tmp_path / "usage.sqlite"),
            policy=policy or read_policy(),
        )
    )


def test_planning_schema_requests_executable_strategy():
    parameters = planning_tool()["function"]["parameters"]
    assert "execution" in parameters["required"]
    assert "investigation" in parameters["properties"] and "direct_query" in parameters["properties"]


def test_structured_investigation_plan_is_validated_before_state_change():
    state = ranked()
    result = apply_plan(state, plan())
    assert result["execution"] == "investigation" and result["investigation"]["nodes"] == GRAPH["nodes"]
    bad = plan()
    bad["investigation"]["nodes"][0]["depends_on"] = ["missing"]
    original = ranked()
    snapshot = copy.deepcopy(original)
    with pytest.raises(ValueError):
        apply_plan(original, bad)
    assert original == snapshot


def test_planned_graph_dispatches_without_another_delegation_decision(tmp_path, local_tools, monkeypatch):
    import unified_agent

    dispatched = []

    async def workflow(arguments, **kwargs):
        dispatched.append(arguments)
        return {"workflow": {"steps": ["plan", "execute", "compose", "validate"]}}, {"status": "completed"}

    monkeypatch.setattr(unified_agent, "run_workflow", workflow)
    model = Decisions([tool("plan_analysis", plan())])
    result, _ = invoke(tmp_path, model)
    assert dispatched and dispatched[0]["nodes"] == GRAPH["nodes"]
    assert len(model.contexts) == 1
    assert any(step["tool"] == "delegate_investigation" for step in result["trace"])


def test_direct_plan_executes_its_query_immediately(tmp_path, local_tools):
    args = {
        "kind": "lookup",
        "target_ref": "none",
        "reason": "查当前订单",
        "execution": "direct",
        "direct_query": {"tool": "analyze_data", "arguments": {"kind": "summary"}},
    }
    model = Decisions([tool("plan_analysis", args), {"content": "当前2792单。[T1]"}])
    result, _ = invoke(tmp_path, model)
    assert result["status"] == "complete" and len(model.contexts) == 2
    assert result["trace"][1]["tool"] == "analyze_data"


def test_clarification_never_executes_a_business_query(tmp_path, local_tools):
    args = {
        "kind": "clarify",
        "target_ref": "none",
        "reason": "对象有真实歧义",
        "execution": "clarify",
        "clarification_question": "你要比较哪两个对象？",
    }
    result, _ = invoke(tmp_path, Decisions([tool("plan_analysis", args)]))
    assert result["status"] == "clarify" and not result["evidence"]


def test_large_rejected_reservation_does_not_block_a_fitting_summary(tmp_path):
    from budget_helpers import EvaluationUsage

    usage = EvaluationUsage(tmp_path / "budget.sqlite", max_tokens=30, max_calls=5, completed_tokens=20)
    policy = read_policy()
    with pytest.raises(BudgetError):
        usage.reserve("test", "answer", 20, policy)
    request = usage.reserve("test", "answer", 5, policy)
    assert request and usage.batch_usage()["committed_tokens"] == 25
    with pytest.raises(BudgetError):
        usage.reserve("test", "answer", 6, policy)


def test_available_small_summary_is_not_rejected_by_fixed_reserve_threshold(tmp_path, local_tools):
    class Model:
        def call(self, messages, job, phase, tools=None, **kwargs):
            c = json.loads(messages[1]["content"])
            if tools is None:
                return {"choices": [{"message": {"content": "已有真实订单数据，买家覆盖可能影响规模。[T1]"}}]}
            if c.get("observations"):
                raise BudgetError("停止继续调查，尝试总结已有证据。")
            return {"choices": [{"message": tool("analyze_data", {"kind": "summary"})}]}

    result, _ = invoke(tmp_path, Model(), new_state(SCOPE), dict(read_policy(), daily_token_budget=5000))
    assert result["answer_method"] == "budgeted_evidence_synthesis" and "可能影响" in result["answer"]


def test_progress_does_not_duplicate_whole_sql_in_context():
    sql = "SELECT COUNT(*) AS orders FROM orders --" + "x" * 10000
    evidence = {"T1": {"sql": sql, "scope": SCOPE, "rows": [{"orders": 10}]}}
    trace = [{"tool": "readonly_sql", "arguments": {"sql": sql}, "evidence_id": "T1", "transport": "mcp-stdio"}]
    result = build_model_context("分析", new_state(SCOPE), evidence, trace, {"definitions": {}, "sql_tables": {}}, None)
    assert sql not in json.dumps(result["investigation_progress"])
    assert result["investigation_progress"]["available_sources"] == ["T1"]


def test_read_dependency_is_ready_and_targets_are_not_repeated_in_business(tmp_path):
    from agent_runtime.task_store import TaskStore
    from investigation.worker import run_worker

    contexts = []

    class Model:
        def call(self, messages, *args, **kwargs):
            c = json.loads(messages[1]["content"])
            contexts.append(c)
            if not c["evidence_views"]:
                return {"choices": [{"message": tool("read_evidence", {"reference": "up/A1"})}]}
            assert c["ready_to_finish"] is True
            assert "selected_entities" not in c["business"] and "selected_sellers" not in c["business"]
            return {"choices": [{"message": {"content": "现有10单，覆盖差异可能影响规模。"}}]}

    node = {
        "id": "supply",
        "agent": "supply",
        "objective": "复用前置发现",
        "depends_on": ["up"],
        "capabilities": ["metrics"],
        "evidence": ["summary"],
    }
    targets = [{"entity_type": "seller", "seller_id": "a" * 32}]
    task = {
        "parent_id": "test",
        "question": "分析原因",
        "scope": SCOPE,
        "seller_id": "",
        "periods": None,
        "node": node,
        "targets": targets,
        "business": {"sql_tables": {}, "definitions": {}, "selected_entities": targets, "selected_sellers": targets},
    }
    upstream = {
        "up/A1": {
            "scope": SCOPE,
            "seller_id": "",
            "tool": "analyze_data",
            "result": {"intent": "summary", "orders": 10},
        }
    }
    tool_spec = {"type": "function", "function": {"name": "readonly_sql", "parameters": {"type": "object"}}}
    result = asyncio.run(
        run_worker(
            task,
            session=None,
            local_tools=[tool_spec],
            client=Model(),
            job="test",
            store=TaskStore(tmp_path / "tasks.sqlite"),
            upstream=upstream,
        )
    )
    assert result["completion"]["artifact_ids"] == ["up/A1"]


def test_worker_can_page_its_own_result_instead_of_resending_every_row(tmp_path, monkeypatch):
    import mcp_bridge
    from agent_runtime.task_store import TaskStore
    from investigation.worker import run_worker

    async def query(*args, **kwargs):
        return {"sql": "SELECT orders FROM orders", "scope": SCOPE, "rows": [{"orders": i} for i in range(300)]}

    monkeypatch.setattr(mcp_bridge, "call", query)

    class Model:
        def call(self, messages, *args, **kwargs):
            c = json.loads(messages[1]["content"])
            if not c["observations"]:
                return {"choices": [{"message": tool("readonly_sql", {"sql": "SELECT orders FROM orders"})}]}
            assert "A1" in c["evidence_context"]["sources"]
            if not c["evidence_views"]:
                assert len(c["observations"]["A1"]["rows"]) == 25
                assert c["observations"]["A1"]["has_more_rows"] is True
                return {
                    "choices": [
                        {
                            "message": tool(
                                "read_evidence", {"reference": "A1", "section": "rows", "offset": 25, "limit": 25}
                            )
                        }
                    ]
                }
            assert c["evidence_views"][0]["rows"][0]["orders"] == 25
            return {"choices": [{"message": {"content": "已读取所需页面，商品覆盖可能影响订单规模。"}}]}

    node = {
        "id": "supply",
        "agent": "supply",
        "objective": "查看必要数据",
        "depends_on": [],
        "capabilities": ["sql"],
        "evidence": ["sql"],
    }
    task = {
        "parent_id": "test",
        "question": "分析原因",
        "scope": SCOPE,
        "seller_id": "",
        "periods": None,
        "node": node,
        "business": {},
    }
    spec = {"type": "function", "function": {"name": "readonly_sql", "parameters": {"type": "object"}}}
    result = asyncio.run(
        run_worker(
            task,
            session=None,
            local_tools=[spec],
            client=Model(),
            job="test",
            store=TaskStore(tmp_path / "tasks.sqlite"),
            upstream={},
        )
    )
    assert len(result["artifacts"]["A1"]["result"]["rows"]) == 300
    assert result["completion"]["artifact_ids"] == ["A1"]


def test_real_client_request_path_executes_the_planners_graph(tmp_path):
    from agent_runtime.task_store import TaskStore
    from check_demo import QUESTIONS, ScriptedModel
    from conversation_store import ConversationStore
    from llm_runtime import GuardedClient
    from studio_backend import StudioService

    model = ScriptedModel()
    payloads = []

    class Reply:
        status_code = 200

        def __init__(self, data):
            self.data = data

        def json(self):
            return self.data

    def transport(url, **kwargs):
        payload = kwargs["json"]
        payloads.append(payload)
        response = model.call(payload["messages"], "offline-provider", "answer", payload.get("tools"))
        return Reply(dict(response, usage={"prompt_tokens": 120, "completion_tokens": 80, "total_tokens": 200}))

    usage = UsageStore(tmp_path / "provider.sqlite")
    settings = Settings("offline", "https://offline.invalid", "scripted-provider")
    client = GuardedClient(settings, read_policy(), usage, transport)
    tasks = TaskStore(tmp_path / "tasks.sqlite")

    async def agent(question, state):
        return await run(question, state, settings=settings, client=client, store=usage, task_store=tasks)

    service = StudioService(
        store=ConversationStore(tmp_path / "conversations.sqlite"), agent=agent, usage_reader=usage.snapshot
    )
    first = service.ask({"question": QUESTIONS[0], "scope": SCOPE})
    assert first["response"]["status"] == "complete", first["response"]
    second = service.ask({"question": QUESTIONS[1], "scope": SCOPE, "thread_id": first["thread_id"]})
    response = second["response"]
    assert response["status"] == "complete", response
    assert response["analysis_plan"]["execution"] == "investigation"
    assert "[T2]" in response["answer"], response["answer"]
    assert response["trace"][0]["tool"] == "plan_analysis" and response["trace"][1]["tool"] == "delegate_investigation"
    planner = next(i for i, event in enumerate(model.events) if event["available_tools"] == ["plan_analysis"])
    assert model.events[planner + 1]["actor"] != "coordinator"
    planning_payload = next(
        p for p in payloads if [t["function"]["name"] for t in p.get("tools", [])] == ["plan_analysis"]
    )
    planning_input = json.loads(planning_payload["messages"][1]["content"])
    assert planning_input["domain_capabilities"] and planning_input["business"]["sql_tables"]
    task = tasks.load(response["trace"][1]["task_id"])
    assert set(task["nodes"]) == {"overview", "goods", "customers", "business"}
    assert task["nodes"]["business"]["task"]["dependency_handoffs"]["customers"]["findings"]
    assert usage.snapshot()["confirmed_tokens"] == len(payloads) * 200


def test_partial_professional_task_still_produces_an_analysis(tmp_path, local_tools, monkeypatch):
    import mcp_bridge
    import unified_agent

    monkeypatch.setattr(mcp_bridge, "call", unified_agent.call)
    graph = {
        "nodes": [
            {
                "id": "overview",
                "agent": "supply",
                "objective": "分析已有数据，登记天气缺口",
                "depends_on": [],
                "capabilities": ["metrics", "historical_weather"],
                "evidence": ["summary"],
            }
        ]
    }

    class Model:
        def call(self, messages, job, phase, tools=None, **kwargs):
            c = json.loads(messages[1]["content"])
            names = {item["function"]["name"] for item in tools or []}
            if names == {"plan_analysis"}:
                args = plan()
                args["investigation"] = graph
                return {"choices": [{"message": tool("plan_analysis", args)}]}
            if "objective" in c:
                if not c["observations"]:
                    return {"choices": [{"message": tool("analyze_data", {"kind": "summary"})}]}
                return {"choices": [{"message": {"content": "已取得2792单，商品覆盖可能影响规模。"}}]}
            if "evidence" in c:
                return {"choices": [{"message": {"content": "当前2792单，买家覆盖可能影响规模，天气尚无数据。[T1]"}}]}
            raise ValueError("Unexpected model state")

    result, _ = invoke(tmp_path, Model())
    assert result["status"] == "partial" and "可能影响规模" in result["answer"]
    assert result["answer_method"] == "coordinator_synthesis" and result["evidence"]


def test_unknown_model_usage_never_triggers_another_summary_call(tmp_path, local_tools):
    from llm_runtime import ModelError

    class Model:
        calls = 0

        def call(self, messages, job, phase, tools=None, **kwargs):
            self.calls += 1
            c = json.loads(messages[1]["content"])
            if c.get("observations"):
                raise ModelError("模型返回未知用量，停止请求。")
            if tools is None:
                raise AssertionError("Must not retry a model with unknown usage")
            return {"choices": [{"message": tool("analyze_data", {"kind": "summary"})}]}

    model = Model()
    result, _ = invoke(tmp_path, model, new_state(SCOPE))
    assert model.calls == 2 and result["error_type"] == "ModelError"
    assert result.get("answer_method") != "budgeted_evidence_synthesis"


def test_real_client_rejects_a_plan_without_execution_strategy(tmp_path, local_tools):
    from llm_runtime import GuardedClient

    payloads = []
    responses = [
        tool("plan_analysis", {"kind": "lookup", "target_ref": "none", "reason": "遗漏执行策略"}),
        tool(
            "plan_analysis",
            {
                "kind": "lookup",
                "target_ref": "none",
                "reason": "查询订单",
                "execution": "direct",
                "direct_query": {"tool": "analyze_data", "arguments": {"kind": "summary"}},
            },
        ),
        {"content": "当前2792单。[T1]"},
    ]

    class Reply:
        status_code = 200

        def __init__(self, data):
            self.data = data

        def json(self):
            return self.data

    def transport(url, **kwargs):
        payloads.append(kwargs["json"])
        message = responses.pop(0)
        return Reply(
            {
                "choices": [{"message": message}],
                "usage": {"prompt_tokens": 120, "completion_tokens": 80, "total_tokens": 200},
            }
        )

    usage = UsageStore(tmp_path / "guard.sqlite")
    settings = Settings("offline", "https://offline.invalid", "offline")
    client = GuardedClient(settings, read_policy(), usage, transport)
    response, _ = asyncio.run(run("分析这些商家", ranked(), settings=settings, client=client, store=usage))
    assert response["status"] == "complete" and len(payloads) == 3
    assert response["analysis_plan"]["execution"] == "direct"
    feedback = json.loads(payloads[1]["messages"][1]["content"])["feedback"]
    assert "execution" in feedback


@pytest.mark.parametrize("change", ["unknown_agent", "cycle", "missing_graph", "contradictory_clarify"])
def test_invalid_executable_plans_are_atomic(change):
    state = ranked()
    before = copy.deepcopy(state)
    args = plan()
    if change == "unknown_agent":
        args["investigation"]["nodes"][0]["agent"] = "invented"
    elif change == "cycle":
        args["investigation"]["nodes"][0]["depends_on"] = ["overview"]
    elif change == "missing_graph":
        args.pop("investigation")
    else:
        args["kind"] = "clarify"
    with pytest.raises(ValueError):
        apply_plan(state, args)
    assert state == before


def test_fresh_request_can_plan_and_dispatch_without_prior_ranking(tmp_path, local_tools, monkeypatch):
    import unified_agent

    seen = []

    async def workflow(args, **kwargs):
        seen.append(args)
        return {"workflow": {"steps": []}}, {"status": "completed"}

    monkeypatch.setattr(unified_agent, "run_workflow", workflow)
    args = plan()
    args.update(kind="lookup", target_ref="none")
    invoke(tmp_path, Decisions([tool("plan_analysis", args)]), new_state(SCOPE))
    assert seen and seen[0]["nodes"] == GRAPH["nodes"]


def test_real_guarded_summary_fits_below_the_nominal_reserve(tmp_path, local_tools):
    from llm_runtime import GuardedClient

    class Store(UsageStore):
        attempts = 0

        def reserve(self, job, phase, tokens, policy):
            self.attempts += 1
            if self.attempts == 2:
                raise BudgetError("停止扩展调查，尝试按实际预算总结。")
            return super().reserve(job, phase, tokens, policy)

    usage = Store(tmp_path / "small-summary.sqlite")
    payloads = []

    class Reply:
        status_code = 200

        def __init__(self, data):
            self.data = data

        def json(self):
            return self.data

    def transport(url, **kwargs):
        payload = kwargs["json"]
        payloads.append(payload)
        if payload.get("tools"):
            message = tool("analyze_data", {"kind": "summary"})
            receipt = {"prompt_tokens": 19000, "completion_tokens": 1000, "total_tokens": 20000}
        else:
            message = {"content": "当前2792单，买家覆盖可能影响规模。[T1]"}
            receipt = {"prompt_tokens": 120, "completion_tokens": 80, "total_tokens": 200}
        return Reply({"choices": [{"message": message}], "usage": receipt})

    policy = dict(read_policy(), daily_token_budget=50000)
    settings = Settings("offline", "https://offline.invalid", "offline")
    client = GuardedClient(settings, policy, usage, transport)
    response, _ = asyncio.run(
        run("分析整体经营", new_state(SCOPE), settings=settings, policy=policy, client=client, store=usage)
    )
    assert response["answer_method"] == "budgeted_evidence_synthesis", response
    assert len(payloads) == 2 and usage.attempts == 3
    assert usage.snapshot()["today_committed"] == 20200 <= 50000
    assert response["status"] == "partial" and "可能影响规模" in response["answer"]


def test_unknown_receipt_blocks_new_calls_in_same_job_but_not_pending_parallel_calls(tmp_path):
    from llm_runtime import ModelError

    usage = UsageStore(tmp_path / "uncertain.sqlite")
    policy = dict(read_policy(), max_calls_per_question=10)
    first = usage.reserve("shared-job", "answer", 5, policy)
    second = usage.reserve("shared-job", "answer", 7, policy)
    assert first and second
    usage.settle(first, None)
    with pytest.raises(ModelError, match="未确认|未知"):
        usage.reserve("shared-job", "answer", 5, policy)
    assert usage.snapshot()["requests"] == 2


def test_unknown_worker_usage_stops_synthesis_before_another_provider_request(tmp_path, local_tools, monkeypatch):
    import mcp_bridge
    import unified_agent
    from llm_runtime import GuardedClient

    monkeypatch.setattr(mcp_bridge, "call", unified_agent.call)
    payloads = []

    class Reply:
        status_code = 200

        def __init__(self, data):
            self.data = data

        def json(self):
            return self.data

    def transport(url, **kwargs):
        payload = kwargs["json"]
        payloads.append(payload)
        c = json.loads(payload["messages"][1]["content"])
        if "objective" in c:
            if c["observations"]:
                return Reply({"choices": [{"message": {"content": "已取得数据。"}}]})
            message = tool("analyze_data", {"kind": "summary"})
        elif "evidence" in c:
            raise AssertionError("Unknown worker usage must stop further paid synthesis")
        else:
            message = tool("plan_analysis", plan())
        return Reply(
            {
                "choices": [{"message": message}],
                "usage": {"prompt_tokens": 120, "completion_tokens": 80, "total_tokens": 200},
            }
        )

    usage = UsageStore(tmp_path / "worker-unknown.sqlite")
    settings = Settings("offline", "https://offline.invalid", "offline")
    client = GuardedClient(settings, read_policy(), usage, transport)
    response, _ = asyncio.run(run("分析这些商家", ranked(), settings=settings, store=usage, client=client))
    assert len(payloads) == 3
    assert response["error_type"] == "ModelError" and response["unconfirmed_tokens"] > 0


def test_sql_preview_keeps_source_kind_without_repeating_sql_text():
    from assistant_reporting import compact

    result = compact({"sql": "SELECT COUNT(*) AS orders FROM orders", "rows": [{"orders": 10}]})
    assert result["kind"] == "sql" and "sql" not in result

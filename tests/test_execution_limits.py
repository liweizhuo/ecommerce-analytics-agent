"""场景阈值的确定性回归：真实只读SQL/MCP，模型使用替身，禁止外网。"""

import asyncio
import copy
import json
import sys
from pathlib import Path

import duckdb
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
import data_tools
import unified_agent
from agent_runtime.task_store import TaskStore
from assistant_policy import AssistantLimits
from data_tools import query_sql, validated_sql
from execution_limits import current_limits, current_profile, execution_scope, read_limits_config, select_profile
from investigation.worker import run_worker
from llm_runtime import GuardedClient, Settings, UsageStore, read_policy
from mcp_bridge import call, connect, model_tools
from test_business_orchestration import Model, node
from test_evidence_trust import OBSERVATION, SCOPE, Decisions, tool
from test_evidence_trust import local_tools as local_tools
from test_unified_mcp import Response
from unified_agent import new_state, run


@pytest.fixture
def configurable(tmp_path, monkeypatch):
    config = json.loads((ROOT / "configs/agent_limits.json").read_text(encoding="utf-8"))
    path = tmp_path / "limits.json"
    monkeypatch.setenv("OLIST_AGENT_LIMITS_FILE", str(path))

    def write(profile=None, **changes):
        if profile:
            config["profiles"][profile].update(changes)
        path.write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")
        return config

    write()
    return write


def test_profiles_are_automatic_and_document_every_value(configurable):
    config = read_limits_config()
    assert select_profile("订单总数") == "interactive"
    assert select_profile("调查为什么这些商家订单多") == "investigation"
    assert select_profile("继续", {"entity_context": {"objects": [{"seller_id": "a" * 32}]}}) == "investigation"
    for profile in config["profiles"].values():
        for key in set(profile) - {"_notes"}:
            assert profile["_notes"][key]["why"] and profile["_notes"][key]["risk"]
    configurable("interactive", sql_rows=7)
    assert current_limits().sql_rows == 7


def test_invalid_config_fails_closed_instead_of_using_magic_defaults(configurable):
    configurable("investigation", tools_per_step=0)
    with pytest.raises(ValueError, match="正整数"):
        read_limits_config()


def test_profile_isolation_across_concurrent_requests_and_threads(configurable):
    async def request(profile):
        with execution_scope(profile):
            await asyncio.sleep(0)
            return current_profile(), await asyncio.to_thread(lambda: current_limits().sql_rows)

    async def check():
        return await asyncio.gather(request("interactive"), request("investigation"))

    assert asyncio.run(check()) == [("interactive", 100), ("investigation", 1000)]
    assert current_profile() == "interactive"


def test_sql_limits_and_timer_are_configurable_without_weakening_ast(configurable, monkeypatch):
    intervals = []
    timer = data_tools.threading.Timer

    def capture(seconds, callback):
        intervals.append(seconds)
        return timer(seconds, callback)

    monkeypatch.setattr(data_tools.threading, "Timer", capture)
    configurable("interactive", sql_rows=7, sql_timeout_seconds=2)
    configurable("investigation", sql_rows=13, sql_timeout_seconds=9)
    for profile, rows, timeout in [("interactive", 7, 2), ("investigation", 13, 9)]:
        with execution_scope(profile):
            result = query_sql(SCOPE, "SELECT order_id FROM orders")
            assert result["row_limit"] == rows and len(result["rows"]) == rows and result["truncated"]
            assert intervals[-1] == timeout
            with pytest.raises(ValueError):
                validated_sql("SELECT * FROM read_csv('secret.csv')")


def test_sql_length_profile_and_real_interrupt_still_protect_resources(configurable):
    sql = "SELECT COUNT(*) FROM orders /*" + "x" * 4500 + "*/"
    with execution_scope("interactive"):
        with pytest.raises(ValueError, match="长度"):
            validated_sql(sql)
    configurable("investigation", sql_timeout_seconds=1)
    with execution_scope("investigation"):
        assert query_sql(SCOPE, sql)["rows"]
        with pytest.raises(duckdb.InterruptException):
            query_sql(
                dict(SCOPE, category="全部"),
                "SELECT SUM(ABS(a.item_value-b.item_value)) FROM orders a CROSS JOIN orders b",
            )


def test_real_mcp_receives_host_profile_and_hides_it_from_model(configurable):
    configurable("investigation", sql_rows=11)

    async def check():
        with execution_scope("investigation"):
            async with connect() as session:
                tools = await model_tools(session)
                assert all("execution_profile" not in t["function"]["parameters"]["properties"] for t in tools)
                result = await call(session, "readonly_sql", {"sql": "SELECT order_id FROM orders"}, SCOPE)
                assert result["row_limit"] == 11 and len(result["rows"]) == 11
                with pytest.raises(ValueError, match="宿主"):
                    await call(
                        session, "readonly_sql", {"sql": "SELECT 1", "execution_profile": "investigation"}, SCOPE
                    )

    asyncio.run(check())


def test_runtime_profile_preserves_financial_authorization(configurable):
    original = read_policy()
    with execution_scope("investigation"):
        policy = AssistantLimits.from_policy(original).runtime_policy(original)
    assert policy["daily_token_budget"] == original["daily_token_budget"]
    assert policy["total_token_budget"] == original["total_token_budget"]
    assert policy["max_input_bytes_per_call"] == read_limits_config()["profiles"]["investigation"]["input_bytes"]


def run_fake(tmp_path, model, question):
    return asyncio.run(
        run(
            question,
            new_state(SCOPE),
            client=model,
            settings=Settings("fake", "https://offline.invalid", "m"),
            store=UsageStore(tmp_path / "usage.sqlite"),
            policy=read_policy(),
        )
    )


def test_investigation_executes_two_tools_in_one_decision_round(configurable, local_tools, tmp_path):
    configurable("investigation", max_decisions=2, tools_per_step=2)
    batch = {
        "tool_calls": tool("analyze_data", {"kind": "summary"})["tool_calls"]
        + tool("analyze_data", {"kind": "status"})["tool_calls"]
    }
    model = Decisions([batch, {"content": "订单2792单。[T1][T2]"}])
    result, _ = run_fake(tmp_path, model, "调查订单")
    assert result["status"] == "complete" and set(result["evidence"]) == {"T1", "T2"}
    assert len(model.contexts) == 2 and result["execution_profile"] == "investigation"


def test_interactive_rejects_over_limit_batch_before_any_execution(configurable, local_tools, tmp_path):
    configurable("interactive", max_decisions=1, tools_per_step=1)
    batch = {"tool_calls": tool("analyze_data", {"kind": "summary"})["tool_calls"] * 2}
    result, _ = run_fake(tmp_path, Decisions([batch]), "订单总数")
    assert not result["evidence"] and not any(t["tool"] == "analyze_data" for t in result["trace"])


def test_deep_large_input_completes_with_real_client_guards(configurable, local_tools, tmp_path, monkeypatch):
    payloads = []

    async def query(session, name, args, scope):
        return (
            {"definitions": {}, "sql_tables": {}}
            if name == "describe_data"
            else dict(copy.deepcopy(OBSERVATION), note="x" * 45000)
        )

    def transport(url, **kwargs):
        payloads.append(kwargs["json"])
        return Response(
            tool("analyze_data", {"kind": "summary"}) if len(payloads) == 1 else {"content": "订单2792单。[T1]"}
        )

    monkeypatch.setattr(unified_agent, "call", query)
    store = UsageStore(tmp_path / "large.sqlite")
    settings = Settings("fake", "https://offline.invalid", "m")
    policy = dict(read_policy(), daily_token_budget=1000000)  # Isolated transport test, independent of calendar grants.
    client = GuardedClient(settings, policy, store, transport)
    result, _ = asyncio.run(
        run("深度调查为什么订单多", new_state(SCOPE), client=client, settings=settings, policy=policy, store=store)
    )
    assert result["status"] == "complete" and len(payloads) == 2
    assert len(json.dumps(payloads[-1], ensure_ascii=False).encode()) > 36000
    assert payloads[-1]["parallel_tool_calls"] is True


def test_partial_missing_capability_and_discovered_tool_keep_available_work(configurable, tmp_path):
    model = Model()
    task = {
        "parent_id": "test",
        "question": "调查经营和库存",
        "scope": SCOPE,
        "seller_id": "",
        "periods": None,
        "node": node("baseline", "supply", "metrics", "summary"),
    }
    task["node"]["capabilities"].append("inventory")

    async def check():
        async with connect() as session:
            tools = [t for t in await model_tools(session) if t["function"]["name"] == "analyze_data"]
            return await run_worker(
                task,
                session=session,
                local_tools=tools,
                client=model,
                job="test",
                store=TaskStore(tmp_path / "tasks.sqlite"),
                upstream={},
            )

    result = asyncio.run(check())
    assert result["status"] == "partial" and result["artifacts"]["A1"]["result"]["rows"][0]["orders"] == 2792
    assert {gap["capability"] for gap in result["gaps"]} == {"inventory", "tool_discovery"}


def test_worker_step_limit_comes_from_profile(configurable, tmp_path):
    configurable("investigation", worker_steps=2)

    class Invalid:
        calls = 0

        def call(self, *args, **kwargs):
            self.calls += 1
            return {"choices": [{"message": tool("not_authorized", {})}]}

    model = Invalid()
    task = {
        "parent_id": "test",
        "question": "调查经营",
        "scope": SCOPE,
        "seller_id": "",
        "periods": None,
        "node": node("baseline", "operations", "metrics", "summary"),
    }

    async def check():
        async with connect() as session:
            return await run_worker(
                task,
                session=session,
                local_tools=await model_tools(session),
                client=model,
                job="test",
                store=TaskStore(tmp_path / "steps.sqlite"),
                upstream={},
            )

    result = asyncio.run(check())
    assert model.calls == 2 and result["status"] == "partial" and not result["artifacts"]


def test_real_tool_choice_promotes_without_requiring_question_keywords(
    configurable, local_tools, tmp_path, monkeypatch
):
    async def specialist(*args, **kwargs):
        assert current_profile() == "investigation"
        return {"agent": "经营与统计 Agent", "steps": [], "observations": [OBSERVATION], "summary": "查到订单"}

    monkeypatch.setattr(unified_agent, "execute_specialist", specialist)
    model = Decisions([tool("delegate_data_agent", {"task": "调查订单"}), {"content": "订单2792单。[T1]"}])
    result, _ = run_fake(tmp_path, model, "继续")
    assert result["status"] == "complete" and result["execution_profile"] == "investigation"


def test_worker_batch_uses_one_model_step_and_retains_both_artifacts(configurable, tmp_path):
    configurable("investigation", worker_steps=2, tools_per_step=2)

    class BatchModel(Model):
        def call(self, messages, job, *args, **kwargs):
            context = json.loads(messages[1]["content"])
            if not context["observations"]:
                return {
                    "choices": [
                        {
                            "message": {
                                "tool_calls": tool("analyze_data", {"kind": "summary"})["tool_calls"]
                                + tool("analyze_data", {"kind": "status"})["tool_calls"]
                            }
                        }
                    ]
                }
            return super().call(messages, job, *args, **kwargs)

    task = {
        "parent_id": "test",
        "question": "调查经营",
        "scope": SCOPE,
        "seller_id": "",
        "periods": None,
        "node": node("baseline", "operations", "metrics", "summary"),
    }

    async def check():
        async with connect() as session:
            return await run_worker(
                task,
                session=session,
                local_tools=await model_tools(session),
                client=BatchModel(),
                job="test",
                store=TaskStore(tmp_path / "batch.sqlite"),
                upstream={},
            )

    result = asyncio.run(check())
    assert result["status"] == "completed" and set(result["artifacts"]) == {"A1", "A2"}
    assert [event["step"] for event in result["events"] if event["event"] == "artifact_created"] == [0, 0]


@pytest.mark.parametrize(
    "extra", [tool("complete_task", {}), tool("change_context", {"seller_id": ""}), tool("not_authorized", {})]
)
def test_deep_batch_cannot_smuggle_control_or_unauthorized_tools(configurable, extra):
    from tool_protocol import parse_tool_requests

    calls = tool("analyze_data", {"kind": "summary"})["tool_calls"] + extra["tool_calls"]
    with execution_scope("investigation"):
        with pytest.raises(ValueError):
            parse_tool_requests({"tool_calls": calls}, {"analyze_data", "complete_task", "change_context"})


def test_limits_configuration_invalidates_answer_cache(configurable):
    from assistant_cache import cache_key

    settings = Settings("fake", "https://offline.invalid", "m")
    state = new_state(SCOPE)
    first = cache_key("订单", state, settings, "v", 1)
    configurable("investigation", sql_rows=200)
    assert cache_key("订单", state, settings, "v", 1) != first

"""证据跨轮隔离与真实跨请求缓存回归；模型决策固定，不访问外部模型。"""

import asyncio
import copy
import json
import re
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import unified_agent
from llm_runtime import Settings, UsageStore, read_policy
from test_unified_mcp import API, kwargs
from unified_agent import new_state, run

SCOPE = {"start": "2016-09-04", "end": "2018-10-17", "state": "全部", "category": "baby", "min_orders": 100}
OBSERVATION = {"kind": "data", "intent": "summary", "scope": SCOPE, "rows": [{"orders": 2792}]}


def tool(name, arguments):
    return {"tool_calls": [{"function": {"name": name, "arguments": json.dumps(arguments)}}]}


class Decisions:
    def __init__(self, messages):
        self.messages = iter(messages)
        self.contexts = []

    def call(self, messages, *args, **kwargs):
        self.contexts.append(json.loads(messages[1]["content"]))
        return {"choices": [{"message": next(self.messages)}]}


@pytest.fixture
def local_tools(monkeypatch):
    @asynccontextmanager
    async def connection():
        yield object()

    async def describe(session):
        return [{"type": "function", "function": {"name": "analyze_data", "parameters": {"type": "object"}}}]

    async def query(session, name, arguments, scope):
        if name == "describe_data":
            return {"definitions": {}, "sql_tables": {}}
        if name == "change_context":
            return {"scope": copy.deepcopy(scope), "seller_id": arguments.get("seller_id", "")}
        assert name == "analyze_data"
        return dict(copy.deepcopy(OBSERVATION), scope=copy.deepcopy(scope), seller_id=arguments.get("seller_id", ""))

    monkeypatch.setattr(unified_agent, "connect", connection)
    monkeypatch.setattr(unified_agent, "model_tools", describe)
    monkeypatch.setattr(unified_agent, "call", query)


def invoke(tmp_path, state, model, question="接着上次说说"):
    return asyncio.run(
        run(
            question,
            state,
            client=model,
            store=UsageStore(tmp_path / "usage.sqlite"),
            settings=Settings("fake", "https://offline.invalid", "test-model"),
            policy=read_policy(),
        )
    )


def test_prior_observation_never_becomes_current_evidence(tmp_path, local_tools):
    state = new_state(SCOPE)
    state["last_observation"] = copy.deepcopy(OBSERVATION)
    state["history"] = [{"question": "订单数", "scope": SCOPE, "evidence": {"T1": OBSERVATION}}]
    model = Decisions([{"content": "订单共有2792单。"}])
    result, _ = invoke(tmp_path, state, model)
    assert not result["evidence"], "历史观察不能被重新命名为本轮 T0"
    assert "[T" not in result["answer"] and "2792" not in result["answer"]


def test_zero_observation_specialist_has_no_sources(tmp_path, local_tools, monkeypatch):
    async def empty_worker(*args, **kwargs):
        return {"agent": "评论与体验 Agent", "steps": [], "observations": [], "summary": "未获得新证据"}

    monkeypatch.setattr(unified_agent, "execute_specialist", empty_worker)
    model = Decisions(
        [
            tool("analyze_data", {"kind": "summary"}),
            tool("delegate_review_agent", {"task": "核实评论"}),
            {"content": "订单共有2792单。[T1]"},
        ]
    )
    result, _ = invoke(tmp_path, new_state(SCOPE), model, "查订单并核实评论")
    assert result["trace"][1]["result"]["source_ids"] == []
    assert set(result["evidence"]) == {"T1"}


def test_same_question_next_serialized_request_is_free_cache_hit(tmp_path):
    api = API()
    arguments = kwargs(tmp_path, api)
    first, state = asyncio.run(run("母婴差评比例是多少", new_state(SCOPE), **arguments))
    assert first["tokens"] > 0
    assert state["last_observation_origin"]["turn_id"] == first["turn_id"]
    state = json.loads(json.dumps(state, ensure_ascii=False))
    state["history"] = [{"question": "当前会话保留的历史"}]
    count = len(api.calls)
    second, restored = asyncio.run(run("母婴差评比例是多少", state, **arguments))
    assert second["cache_hit"] is True and second["tokens"] == 0
    assert len(api.calls) == count
    assert restored["history"] == state["history"]


IDS = ["6560211a19b47992c3666cc44a7e94c0", "4a3ca9315b744ce9f8e9374361493884"]


def ranked_state():
    from conversation_context import remember_ranking

    state = new_state(SCOPE)
    ranking = {"intent": "ranking", "scope": SCOPE, "rows": [{"group": sid, "orders": 10} for sid in IDS]}
    remember_ranking(state, ranking, "排名")
    state["last_observation"] = ranking
    state["last_observation_origin"] = {"turn_id": "previous-turn", "scope": SCOPE}
    return state


def test_prior_channel_has_turn_and_scope_but_is_never_citable(tmp_path, local_tools, monkeypatch):
    seen = []
    original = unified_agent.verify_answer

    def verify(answer, evidence, question=""):
        seen.append(copy.deepcopy(evidence))
        return original(answer, evidence, question)

    monkeypatch.setattr(unified_agent, "verify_answer", verify)
    state = new_state(SCOPE)
    state.update(
        last_observation=copy.deepcopy(OBSERVATION),
        last_observation_origin={"turn_id": "previous-turn", "scope": SCOPE},
    )
    model = Decisions([tool("analyze_data", {"kind": "summary"}), {"content": "订单2792单。[T0]"}])
    result, _ = invoke(tmp_path, state, model)
    context = model.contexts[0]
    prior = context["prior_observation"]
    assert prior["context_only"] and prior["source_turn_id"] == "previous-turn" and prior["scope"] == SCOPE
    assert "evidence_id" not in prior and "last_observation" not in context
    assert context["observations"] == {}
    assert all("T0" not in sources for sources in seen)
    assert set(re.findall(r"\[(T\d+)\]", result["answer"])) <= set(result["evidence"]) == {"T1"}
    assert result["answer_repaired_locally"]


@pytest.mark.parametrize(
    "change",
    [
        {"state": "SP"},
        {"category": "fashion_male_clothing"},
        {"start": "2017-01-01"},
        {"end": "2018-01-01"},
        {"min_orders": 200},
    ],
)
def test_explicit_continuation_rejects_any_scope_change(tmp_path, local_tools, change):
    state = ranked_state()
    state["scope"] = dict(SCOPE, **change)
    model = Decisions([])
    result, after = invoke(tmp_path, state, model, "接着上次分析这些商家")
    assert result["status"] == "clarify" and "重新查询" in result["answer"]
    assert not model.contexts and not result.get("evidence")
    assert not after["seller_id"] and not after.get("entity_context")


def test_ordinal_cannot_bind_old_objects_after_scope_or_category_change():
    from assistant_context import prepare

    state = ranked_state()
    state["scope"] = dict(SCOPE, state="SP")
    for question, current in [("第二个商家", state), ("男装第二个商家", ranked_state())]:
        result, clarification = prepare(question, current)
        assert clarification and not result["seller_id"] and not result.get("reference_binding")
        assert not result.get("entity_context", {}).get("objects")


@pytest.mark.parametrize(
    "question,target", [("第二个商家的订单", "rank:2"), ("这些商家有多少订单", "all"), ("它有多少订单", "rank:1")]
)
def test_reference_resolution_fetches_new_evidence(tmp_path, local_tools, question, target):
    state = ranked_state()
    messages = []
    if target != "rank:2":
        messages.append(tool("plan_analysis", {"kind": "lookup", "target_ref": target, "reason": "继承实际对象"}))
    messages.extend([tool("analyze_data", {"kind": "summary"}), {"content": "订单2792单。[T1]"}])
    model = Decisions(messages)
    result, after = invoke(tmp_path, state, model, question)
    assert set(result["evidence"]) == {"T1"} and result["evidence"]["T1"]["rows"] == OBSERVATION["rows"]
    expected = "" if target == "all" else IDS[int(target[-1]) - 1]
    assert after["seller_id"] == expected
    if target == "all":
        assert result["analysis_plan"]["target_seller_ids"] == IDS
    assert any(item["tool"] == "analyze_data" for item in result["trace"])
    assert set(re.findall(r"\[(T\d+)\]", result["answer"])) == {"T1"}


@pytest.mark.parametrize("text", ["订单有999999单。", "订单有3单。[T1]", "销售持续增长。"])
def test_no_evidence_always_uses_grounded_fallback(tmp_path, local_tools, monkeypatch, text):
    seen = []
    original = unified_agent.grounded_fallback

    def fallback(evidence, question=""):
        seen.append(copy.deepcopy(evidence))
        return original(evidence, question)

    monkeypatch.setattr(unified_agent, "grounded_fallback", fallback)
    result, _ = invoke(tmp_path, new_state(SCOPE), Decisions([{"content": text}]), "分析一下")
    assert seen == [{}] and not result["evidence"]
    assert result["answer"] == original({}) and "[T" not in result["answer"]
    assert not re.search(r"\d", result["answer"])


def test_different_period_coverage_keeps_recorded_comparison_with_scope(tmp_path, local_tools, monkeypatch):
    period = {
        "kind": "period_comparison",
        "scope": SCOPE,
        "period_check": {
            "comparison_allowed": False,
            "issues": [],
            "rows": [
                {"start": "2018-01-01", "end": "2018-08-31", "orders": 200},
                {"start": "2017-01-01", "end": "2017-12-31", "orders": 100},
            ],
        },
        "rows": [{"metric": "orders", "relative_change": 1.0}],
    }

    async def query(session, name, args, scope):
        return {"definitions": {}, "sql_tables": {}} if name == "describe_data" else copy.deepcopy(period)

    monkeypatch.setattr(unified_agent, "call", query)
    result, _ = invoke(
        tmp_path,
        new_state(SCOPE),
        Decisions([tool("analyze_data", {"kind": "summary"}), {"content": "订单增长100%。[T1]"}]),
        "比较两期经营",
    )
    assert "所选期间的已记录数据" in result["answer"] and "订单增长100%" in result["answer"]
    assert "[T1]" in result["answer"]


def test_cache_revalidates_and_preserves_current_history(tmp_path, local_tools, monkeypatch):
    import assistant_cache
    from assistant_cache import cache_key, restore_cached

    state = new_state(SCOPE)
    state["history"] = [{"question": "当前会话"}]
    store = UsageStore(tmp_path / "cache.sqlite")
    key = cache_key("订单总数", state, Settings("fake", "https://offline.invalid", "m"), "test", 1)
    cached_state = new_state(SCOPE)
    cached_state["history"] = [{"question": "其他会话"}]
    store.cache_put(
        key, {"response": {"answer": "999999单。[T9]", "evidence": {"T1": OBSERVATION}}, "state": cached_state}
    )
    seen = []
    original = assistant_cache.verify_answer

    def verify(answer, evidence, question=""):
        seen.append(copy.deepcopy(evidence))
        return original(answer, evidence, question)

    monkeypatch.setattr(assistant_cache, "verify_answer", verify)
    result, restored = restore_cached(store, key, 3600, state, "订单总数")
    assert seen == [{"T1": OBSERVATION}]
    assert "999999" not in result["answer"] and "[T9]" not in result["answer"]
    assert restored["history"] == state["history"] and result["tokens"] == 0


def test_cache_request_snapshot_survives_runtime_changes_but_separates_scope_model_and_data():
    from assistant_cache import cache_key

    settings = Settings("fake", "https://offline.invalid", "m")
    state = new_state(SCOPE)
    before = cache_key("订单总数", state, settings, "test", 1)
    state.update(last_observation=OBSERVATION, recent_questions=["订单总数"])
    state["answer_cache_request"] = {
        "question": "订单总数",
        "request_key": before,
        "returned_fingerprint": cache_key("订单总数", state, settings, "test", 1, use_snapshot=False),
    }
    assert cache_key("订单总数", state, settings, "test", 1) == before
    assert cache_key("订单总数", state, settings, "test", 2) != before
    assert cache_key("订单总数", state, Settings("fake", settings.base_url, "m2"), "test", 1) != before
    state["scope"] = dict(SCOPE, state="SP")
    assert cache_key("订单总数", state, settings, "test", 1) != before


@pytest.mark.parametrize("mode,question", [("metric", "母婴差评比例是多少"), ("ranking", "母婴商家差评排名")])
def test_repeat_cache_survives_tool_created_entity_context(tmp_path, mode, question):
    api = API(mode)
    arguments = kwargs(tmp_path, api)
    first, state = asyncio.run(run(question, new_state(SCOPE), **arguments))
    assert first["status"] == "complete"
    count = len(api.calls)
    second, _ = asyncio.run(run(question, json.loads(json.dumps(state)), **arguments))
    assert second["cache_hit"] and second["tokens"] == 0 and len(api.calls) == count


def test_context_cache_snapshot_does_not_match_another_entity(tmp_path):
    from assistant_cache import cache_key

    state = ranked_state()
    settings = Settings("fake", "https://offline.invalid", "m")
    state["answer_cache_request"] = {
        "question": "它的订单",
        "request_key": "original",
        "returned_fingerprint": cache_key("它的订单", state, settings, "v", 1),
    }
    assert cache_key("它的订单", state, settings, "v", 1) == "original"
    state["seller_id"] = IDS[1]
    assert cache_key("它的订单", state, settings, "v", 1) != "original"


def test_service_cleared_context_still_rejects_old_history_scope(tmp_path, local_tools):
    state = new_state(dict(SCOPE, state="SP"))
    state["history"] = [{"scope": SCOPE, "question": "订单数", "evidence": {"T1": OBSERVATION}}]
    result, _ = invoke(tmp_path, state, Decisions([]))
    assert result["status"] == "clarify" and "重新查询" in result["answer"]


def test_legacy_t0_cache_is_not_replayed(tmp_path):
    from assistant_cache import restore_cached

    store = UsageStore(tmp_path / "legacy.sqlite")
    state = new_state(SCOPE)
    store.cache_put(
        "legacy", {"response": {"answer": "订单2792单。[T0]", "evidence": {"T0": OBSERVATION}}, "state": state}
    )
    assert restore_cached(store, "legacy", 3600, state, "订单数") is None


def test_contextual_question_cache_must_not_cross_different_prior_results():
    from assistant_cache import cache_key

    settings = Settings("fake", "https://offline.invalid", "m")
    a = new_state(SCOPE)
    b = new_state(SCOPE)
    a["last_observation"] = {"scope": SCOPE, "rows": [{"orders": 100}]}
    b["last_observation"] = {"scope": SCOPE, "rows": [{"orders": 200}]}
    assert cache_key("为什么会这样", a, settings, "v", 1) != cache_key("为什么会这样", b, settings, "v", 1)

"""通用对象和持久检查点回归，默认不访问外部模型。"""

import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
from assistant_context import new_state, prepare
from conversation_context import apply_plan, remember_ranking

SCOPE = {"start": "2016-09-04", "end": "2018-10-17", "state": "全部", "category": "全部", "min_orders": 100}
PRODUCTS = ["a" * 32, "b" * 32]


def test_product_ranking_is_not_bound_as_seller():
    state = new_state(SCOPE)
    remember_ranking(
        state,
        {
            "intent": "ranking",
            "group_by": "product",
            "scope": SCOPE,
            "rows": [{"group": p, "orders": 12} for p in PRODUCTS],
        },
        "商品排名",
    )
    assert state["entity_context"]["objects"][0]["entity_type"] == "product"
    plan = apply_plan(state, {"kind": "performance", "target_ref": "rank:2", "reason": "分析第二个商品"})
    assert state["seller_id"] == "" and plan["target_seller_ids"] == []
    assert plan["target_objects"][0]["entity_id"] == PRODUCTS[1]


def test_sql_product_rows_create_typed_candidates():
    from conversation_memory import remember_result

    state = new_state(SCOPE)
    remember_result(
        state,
        {
            "scope": SCOPE,
            "sql": "SELECT product_id, COUNT(*) FROM items GROUP BY product_id",
            "rows": [{"product_id": p, "orders": 10} for p in PRODUCTS],
        },
        "商品销量排行",
        "T1",
        "turn-1",
    )
    assert [x["entity_id"] for x in state["entity_context"]["objects"]] == PRODUCTS
    assert state["entity_context"]["source_turn_id"] == "turn-1"


def test_category_and_region_rankings_preserve_type():
    for kind, values in [
        ("category", ["健康美容", "家具"]),
        ("state", ["SP", "RJ"]),
        ("city", ["SP / sao paulo", "RJ / rio de janeiro"]),
    ]:
        state = new_state(SCOPE)
        remember_ranking(
            state,
            {
                "intent": "ranking",
                "group_by": kind,
                "scope": SCOPE,
                "rows": [{"group": v, "orders": 12} for v in values],
            },
            "排名",
        )
        plan = apply_plan(state, {"kind": "lookup", "target_ref": "all", "reason": "分析这些对象"})
        assert len(plan["target_objects"]) == 2 and not plan["target_seller_ids"]
        assert all(x["entity_type"] == kind for x in plan["target_objects"])


def test_scope_change_does_not_reuse_generic_objects():
    from conversation_memory import remember_result

    state = new_state(SCOPE)
    remember_result(
        state,
        {"scope": SCOPE, "sql": "SELECT product_id FROM items", "rows": [{"product_id": PRODUCTS[0]}]},
        "查商品",
        "T1",
        "turn-1",
    )
    state["scope"] = {**SCOPE, "state": "SP"}
    updated, _ = prepare("分析一下", state)
    assert not updated.get("entity_context", {}).get("objects")
    assert not updated.get("entity_focus")


def test_memory_is_context_only_not_current_evidence():
    from conversation_memory import memory_context, record_turn

    state = new_state(SCOPE)
    record_turn(
        state,
        {
            "turn_id": "one",
            "question": "为什么订单多",
            "scope": SCOPE,
            "answer": "需要比较结构。[T1]",
            "evidence": {"T1": {"orders": 12}},
            "status": "complete",
        },
    )
    view = memory_context(state)
    assert view["context_only"] and view["source_turn_ids"] == ["one"]
    assert "[T1]" not in json.dumps(view, ensure_ascii=False)
    assert "evidence" not in view


def test_completed_checkpoint_replays_without_executing_nodes(tmp_path):
    from conversation_checkpoint import checkpoint_request, invoke_turn

    calls = []

    async def initialize(state):
        return {"route": "investigate"}

    async def direct(state):
        raise AssertionError("unexpected direct path")

    async def investigate(state):
        calls.append(1)
        return {"response": {"answer": "done", "tokens": 7}, "conversation": state["conversation"]}

    async def run():
        with checkpoint_request(tmp_path / "checkpoints.sqlite", "thread-a", "request-a", "fingerprint"):
            first = await invoke_turn(initialize, direct, investigate, {"conversation": {}, "steps": []})
        with checkpoint_request(tmp_path / "checkpoints.sqlite", "thread-a", "request-a", "fingerprint"):
            second = await invoke_turn(initialize, direct, investigate, {"conversation": {}, "steps": []})
        assert first["response"]["tokens"] == 7
        assert second["response"]["tokens"] == 0 and second["response"]["checkpoint_replay"]

    asyncio.run(run())
    assert calls == [1]


def test_checkpoint_request_fingerprint_cannot_change(tmp_path):
    import pytest
    from conversation_checkpoint import checkpoint_request, invoke_turn

    async def prepare(state):
        return {"route": "clarify", "response": {"answer": "clarify"}}

    async def unused(state):
        raise AssertionError("unexpected execution")

    async def run():
        with checkpoint_request(tmp_path / "checkpoints.sqlite", "t", "r", "first"):
            await invoke_turn(prepare, unused, unused, {"conversation": {}, "steps": []})
        with checkpoint_request(tmp_path / "checkpoints.sqlite", "t", "r", "different"):
            with pytest.raises(ValueError):
                await invoke_turn(prepare, unused, unused, {"conversation": {}, "steps": []})

    asyncio.run(run())


def test_service_retry_same_request_does_not_append_or_call_twice(tmp_path):
    from conversation_store import ConversationStore
    from studio_backend import StudioService

    calls = []

    async def agent(question, state):
        calls.append(1)
        return {"question": question, "answer": "本地结果", "scope": SCOPE, "tokens": 7, "evidence": {}}, state

    service = StudioService(
        store=ConversationStore(tmp_path / "conversations.sqlite"), agent=agent, usage_reader=lambda: {}
    )
    payload = {"question": "查订单", "scope": SCOPE, "request_id": "request-one"}
    first = service.ask(payload)
    second = service.ask({**payload, "thread_id": first["thread_id"]})
    assert calls == [1] and len(second["state"]["history"]) == 1
    assert second["response"]["tokens"] == 0 and second["response"]["checkpoint_replay"]


def test_service_recovers_finished_graph_after_conversation_save_failure(tmp_path, monkeypatch):
    import pytest
    from conversation_store import ConversationStore
    from studio_backend import StudioService

    store = ConversationStore(tmp_path / "conversations.sqlite")
    service = StudioService(store=store, usage_reader=lambda: {})
    real_save = store.save

    def failed_save(*args):
        raise OSError("offline simulated write failure")

    monkeypatch.setattr(store, "save", failed_save)
    tid = "client-thread"
    with pytest.raises(OSError):
        service.ask(
            {"question": "哪个商家的订单数最多", "scope": SCOPE, "request_id": "request-one", "new_thread_id": tid}
        )
    monkeypatch.setattr(store, "save", real_save)
    reopened = StudioService(store=ConversationStore(store.path), usage_reader=lambda: {})
    restored = reopened.thread(tid)
    assert len(restored["history"]) == 1 and restored["history"][0]["request_id"] == "request-one"
    assert restored["history"][0]["evidence"] and restored["history"][0]["tokens"] == 0


def test_incomplete_checkpoint_does_not_automatically_repeat_paid_node(tmp_path):
    import pytest
    from conversation_checkpoint import checkpoint_request, invoke_turn

    calls = []

    async def prepare(state):
        return {"route": "investigate"}

    async def paid(state):
        calls.append(1)
        raise RuntimeError("offline crash after possible model charge")

    async def run():
        with checkpoint_request(tmp_path / "checkpoints.sqlite", "t", "r", "same"):
            with pytest.raises(RuntimeError):
                await invoke_turn(prepare, paid, paid, {"conversation": {}, "steps": []})
        with checkpoint_request(tmp_path / "checkpoints.sqlite", "t", "r", "same"):
            with pytest.raises(ValueError):
                await invoke_turn(prepare, paid, paid, {"conversation": {}, "steps": []})

    asyncio.run(run())
    assert calls == [1]


def test_product_followup_queries_selected_product_through_real_mcp(tmp_path):
    from llm_runtime import Settings, UsageStore
    from unified_agent import run

    class Model:
        def call(self, messages, job, *args, **kwargs):
            c = json.loads(messages[1]["content"])
            if "observations" not in c:
                name, arguments = (
                    "plan_analysis",
                    {"kind": "performance", "target_ref": "rank:2", "reason": "承接第二个商品"},
                )
            elif not c["observations"]:
                name = "readonly_sql"
                if c.get("analysis_plan"):
                    obj = c["analysis_plan"]["target_objects"][0]
                    assert obj["entity_type"] == "product" and not c["focus_seller"]
                    arguments = {
                        "sql": "SELECT COUNT(DISTINCT order_id) AS orders FROM items WHERE product_id='"
                        + obj["entity_id"]
                        + "'"
                    }
                else:
                    arguments = {
                        "sql": "SELECT product_id,COUNT(DISTINCT order_id) AS orders FROM items GROUP BY product_id ORDER BY orders DESC LIMIT 3"
                    }
            else:
                return {"choices": [{"message": {"content": "已查询目标商品，可继续比较经营结构。[T1]"}}]}
            return {
                "choices": [
                    {
                        "message": {
                            "tool_calls": [
                                {"function": {"name": name, "arguments": json.dumps(arguments, ensure_ascii=False)}}
                            ]
                        }
                    }
                ]
            }

    settings = Settings("offline", "https://offline.invalid", "offline")
    store = UsageStore(tmp_path / "usage.sqlite")
    first, state = asyncio.run(run("查前三商品", new_state(SCOPE), settings=settings, store=store, client=Model()))
    target = first["evidence"]["T1"]["rows"][1]
    state = json.loads(json.dumps(state))
    second, updated = asyncio.run(run("分析第二个商品", state, settings=settings, store=store, client=Model()))
    assert second["evidence"]["T1"]["rows"][0]["orders"] == target["orders"]
    assert updated["seller_id"] == "" and target["product_id"] in second["evidence"]["T1"]["sql"]
    assert all(key != "T0" for key in second["evidence"])


def test_checkpoint_same_request_id_in_other_thread_is_isolated(tmp_path):
    from conversation_checkpoint import checkpoint_request, invoke_turn

    calls = []

    async def prepare(state):
        return {"route": "investigate"}

    async def execute(state):
        calls.append(state["conversation"]["name"])
        return {"response": {"answer": state["conversation"]["name"], "tokens": 1}}

    async def run():
        outputs = []
        for name in ["first", "second"]:
            with checkpoint_request(tmp_path / "checkpoints.sqlite", name, "same-request", "same"):
                outputs.append(
                    await invoke_turn(prepare, execute, execute, {"conversation": {"name": name}, "steps": []})
                )
        assert [o["response"]["answer"] for o in outputs] == ["first", "second"]

    asyncio.run(run())
    assert calls == ["first", "second"]


def test_memory_summary_is_bounded_but_does_not_delete_history():
    from conversation_memory import memory_limits, record_turn

    state = new_state(SCOPE)
    state["history"] = [{"question": "original"}]
    for i in range(memory_limits()["max_recent_turns"] + 3):
        record_turn(
            state, {"turn_id": str(i), "question": "问题", "answer": "摘要[T9]", "scope": SCOPE, "evidence": {}}
        )
    assert len(state["memory"]["turns"]) == memory_limits()["max_recent_turns"]
    assert state["history"] == [{"question": "original"}]


def test_recovery_closes_checkpoint_iterator_before_database(tmp_path):
    from conversation_checkpoint import checkpoint_request, invoke_turn, recover_completed

    errors = []

    async def prepare(state):
        return {"route": "clarify", "response": {"answer": "done"}}

    async def unused(state):
        raise AssertionError("unexpected node")

    async def run():
        asyncio.get_running_loop().set_exception_handler(lambda loop, context: errors.append(context))
        with checkpoint_request(tmp_path / "checkpoints.sqlite", "thread", "request", "same"):
            await invoke_turn(prepare, unused, unused, {"conversation": {}, "steps": []})
        for _ in range(2):
            assert await recover_completed(tmp_path / "checkpoints.sqlite", "thread")
            await asyncio.sleep(0.02)

    asyncio.run(run())
    assert not errors, errors

import asyncio
import copy
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import agent_runtime.runner as runtime
from agent_runtime.completion import validate_completion
from agent_runtime.task_store import TaskStore
from conversation_context import apply_plan, remember_ranking
from evidence_view import business_view
from llm_runtime import Settings, UsageStore
from seller_performance import seller_peers, seller_profile
from unified_agent import new_state, prepare, run

SCOPE = {"start": "2016-09-04", "end": "2018-10-17", "state": "全部", "category": "全部", "min_orders": 100}
SELLER = "6560211a19b47992c3666cc44a7e94c0"


class Model:
    def __init__(self, mode="performance"):
        self.calls = []
        self.mode = mode

    def call(self, messages, job, *args, **kwargs):
        c = json.loads(messages[1]["content"])
        self.calls.append(c)
        if "entity_context" in c and "observations" not in c:
            name = "plan_analysis"
            params = {
                "kind": self.mode,
                "target_ref": "rank:1",
                "reason": "解释上轮唯一首位商家的横向表现，不是期间增长。",
            }
        elif "artifacts" in c:
            n = len(c["artifacts"])
            names = {t["function"]["name"] for t in args[1]}
            if n:
                assert "seller_profile" not in names
            if n >= 2:
                assert names == {"complete_task"}
            name = ["seller_profile", "seller_peers", "complete_task"][min(n, 2)]
            params = {"artifact_ids": list(c["artifacts"])} if n >= 2 else {}
        elif c.get("observations"):
            return {
                "choices": [{"message": {"content": "这个商家有1,823单，可结合买家覆盖与商品构成解释其经营规模。[T1]"}}]
            }
        else:
            raise AssertionError(c)
        return {
            "choices": [{"message": {"tool_calls": [{"function": {"name": name, "arguments": json.dumps(params)}}]}}]
        }


@pytest.mark.parametrize("question", ["为什么这个商家订单这么多", "为什么它卖得最多"])
def test_real_chat_seller_followup(tmp_path, monkeypatch, question):
    monkeypatch.setattr(runtime, "TaskStore", lambda path: TaskStore(tmp_path / "tasks.sqlite"))
    model = Model()
    kw = {
        "settings": Settings("fake", "https://dashscope.aliyuncs.com/compatible-mode/v1", "qwen-plus"),
        "client": model,
        "store": UsageStore(tmp_path / "usage.sqlite"),
    }
    first, state = asyncio.run(run("哪个商家的订单数最多", new_state(SCOPE), **kw))
    assert not model.calls and not state["seller_id"]
    result, updated = asyncio.run(run(question, state, **kw))
    assert result["status"] == "complete", result
    assert result["seller_id"] == SELLER and result["answer_source"] == "coordinator_seller_analysis"
    assert len(model.calls) == 5 and "99,441" not in result["answer"] and "1,823" in result["answer"]
    assert result["trace"][0]["tool"] == "plan_analysis"
    worker = result["trace"][1]
    assert worker["task_status"] == "completed"
    saved = TaskStore(tmp_path / "tasks.sqlite").load(worker["task_id"])
    assert saved["task"]["seller_id"] == SELLER and saved["task"]["task_type"] == "performance"
    assert all(d["seller_id"] == SELLER and d["scope"] == SCOPE for d in result["evidence"].values())
    assert {d["kind"] for d in result["evidence"].values()} == {"seller_profile", "seller_peers"}
    assert all(not business_view(d)["table"].empty for d in result["evidence"].values())
    assert not any("current_start" in x.get("task", {}) for x in model.calls)
    next_state, _ = prepare("切换到母婴整体", updated)
    assert not next_state["seller_id"] and not next_state.get("entity_context", {}).get("objects")
    cleared, _ = prepare("母婴整体", next_state)
    assert not cleared["seller_id"] and not cleared.get("entity_context", {}).get("objects")


def test_reference_survives_new_observations_and_invalid_reference_rejected():
    state = new_state(SCOPE)
    remember_ranking(
        state,
        {
            "intent": "ranking",
            "rows": [{"group": SELLER, "orders": 1823}, {"group": "5dceca129747e92ff8ef7a997dc4f8ca", "orders": 1000}],
        },
        "排名",
    )
    state["last_observation"] = {"intent": "summary", "rows": [{"orders": 1823}]}
    prepared, _ = prepare("第二个商家的配送", state)
    assert prepared["seller_id"] == "5dceca129747e92ff8ef7a997dc4f8ca"
    with pytest.raises(ValueError):
        apply_plan(state, {"kind": "performance", "target_ref": "rank:9", "reason": "不存在"})
    plan = apply_plan(state, {"kind": "period_change", "target_ref": "rank:1", "reason": "它18年比17年增长了吗"})
    assert plan["seller_id"] == SELLER and plan["kind"] == "period_change"


def test_completion_rejects_wrong_scope_and_wrong_seller():
    profile = seller_profile(SCOPE, SELLER)
    peers = seller_peers(SCOPE, SELLER)
    task = {"task_type": "performance", "scope": SCOPE, "seller_id": SELLER, "metric": "orders"}
    artifacts = {
        key: {"scope": SCOPE, "arguments": {"seller_id": SELLER}, "result": data}
        for key, data in [("A1", profile), ("A2", peers)]
    }
    assert validate_completion(task, artifacts, {"artifact_ids": ["A1", "A2"]})["task_type"] == "performance"
    for field, value in [("seller_id", ""), ("scope", dict(SCOPE, state="SP"))]:
        bad = copy.deepcopy(artifacts)
        bad["A1"]["result"][field] = value
        with pytest.raises(ValueError):
            validate_completion(task, bad, {"artifact_ids": ["A1", "A2"]})
    assert profile["categories"]["sum"] == 1823 and profile["products"]["sum"] == 1823
    assert profile["summary"]["orders"] == next(x for x in peers["rows"] if x["seller_id"] == SELLER)["orders"]


def test_raw_csv_agrees_with_seller_profile():
    import pandas as pd
    from project_paths import DATA_ROOT

    raw = DATA_ROOT / "raw"
    items = pd.read_csv(raw / "olist_order_items_dataset.csv", usecols=["order_id", "seller_id"])
    mapping = items.groupby("order_id").seller_id.agg(["nunique", "first"])
    ids = mapping.index[(mapping["nunique"] == 1) & mapping["first"].eq(SELLER)]
    orders = pd.read_csv(
        raw / "olist_orders_dataset.csv", usecols=["order_id", "customer_id", "order_purchase_timestamp"]
    )
    orders = orders[orders.order_id.isin(ids)]
    customers = pd.read_csv(raw / "olist_customers_dataset.csv", usecols=["customer_id", "customer_unique_id"])
    orders = orders.merge(customers, on="customer_id", validate="many_to_one")
    result = seller_profile(SCOPE, SELLER)["summary"]
    assert result["orders"] == len(orders) == 1823
    assert result["buyers"] == orders.customer_unique_id.nunique() == 1795
    assert result["repeat_buyers"] == int((orders.groupby("customer_unique_id").size() > 1).sum()) == 25


def test_legacy_history_restores_reference_and_ambiguity_can_clarify(tmp_path):
    from conversation_context import restore_context

    state = new_state(SCOPE)
    data = {
        "intent": "ranking",
        "rows": [{"group": SELLER, "orders": 1823}, {"group": "5dceca129747e92ff8ef7a997dc4f8ca", "orders": 1000}],
    }
    state["history"] = [{"question": "商家排名", "scope": SCOPE, "evidence": {"T1": data}}]
    restore_context(state)
    assert len(state["entity_context"]["objects"]) == 2 and state["entity_context"]["focused_ref"] is None

    class Clarifier:
        def call(self, *args, **kw):
            return {
                "choices": [
                    {
                        "message": {
                            "tool_calls": [
                                {
                                    "function": {
                                        "name": "plan_analysis",
                                        "arguments": json.dumps(
                                            {
                                                "kind": "clarify",
                                                "target_ref": "none",
                                                "reason": "你指的是第一名还是第二名商家？",
                                            }
                                        ),
                                    }
                                }
                            ]
                        }
                    }
                ]
            }

    result, _ = asyncio.run(
        run(
            "这个商家怎么样",
            state,
            settings=Settings("fake", "https://dashscope.aliyuncs.com/compatible-mode/v1", "qwen-plus"),
            store=UsageStore(tmp_path / "usage.sqlite"),
            client=Clarifier(),
        )
    )
    assert result["status"] == "clarify" and not result["evidence"]


def test_period_followup_keeps_seller_and_uses_period_contract(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime, "TaskStore", lambda path: TaskStore(tmp_path / "tasks.sqlite"))

    class PeriodModel(Model):
        def call(self, messages, job, *args, **kw):
            c = json.loads(messages[1]["content"])
            if "artifacts" in c:
                self.calls.append(c)
                art = c["artifacts"]
                name = "change_contributions" if not art else "complete_task"
                params = {"dimension": "state"} if not art else {"artifact_ids": list(art)}
            elif c.get("observations"):
                self.calls.append(c)
                return {"choices": [{"message": {"content": "本轮已查询实际期间数据，可继续分析地区结构。[T1]"}}]}
            elif c.get("analysis_plan"):
                self.calls.append(c)
                assert c["focus_seller"] == SELLER
                name = "delegate_business_agent"
                params = {
                    "current_start": "2018-01-01",
                    "current_end": "2018-10-17",
                    "reference_start": "2017-01-01",
                    "reference_end": "2017-12-31",
                    "metric": "orders",
                    "dimensions": ["state"],
                }
            else:
                return super().call(messages, job, *args, **kw)
            return {
                "choices": [
                    {"message": {"tool_calls": [{"function": {"name": name, "arguments": json.dumps(params)}}]}}
                ]
            }

    model = PeriodModel("period_change")
    kw = {
        "settings": Settings("fake", "https://dashscope.aliyuncs.com/compatible-mode/v1", "qwen-plus"),
        "store": UsageStore(tmp_path / "usage.sqlite"),
        "client": model,
    }
    first, state = asyncio.run(run("哪个商家的订单数最多", new_state(SCOPE), **kw))
    result, _ = asyncio.run(run("它18年比17年订单增长了吗", state, **kw))
    assert result["status"] == "complete", result
    assert result["seller_id"] == SELLER and result["analysis_plan"]["kind"] == "period_change"
    for entry in result["trace"]:
        if entry.get("task_id"):
            task = TaskStore(tmp_path / "tasks.sqlite").load(entry["task_id"])["task"]
            assert (
                task["seller_id"] == SELLER
                and task["current_start"] == "2018-01-01"
                and task["reference_start"] == "2017-01-01"
            )


def test_user_selected_peer_is_not_replaced_by_automatic_cohort():
    state = new_state(SCOPE)
    second = "5dceca129747e92ff8ef7a997dc4f8ca"
    remember_ranking(state, {"intent": "ranking", "rows": [{"group": SELLER}, {"group": second}]}, "商家排名")
    prepared, _ = prepare("看看第二个商家的配送", state)
    assert prepared["entity_context"]["focused_ref"] == "rank:2"
    plan = apply_plan(
        prepared,
        {"kind": "performance", "target_ref": "rank:2", "comparison_ref": "rank:1", "reason": "它与第一名相比"},
    )
    assert plan["seller_id"] == second and plan["comparison_seller_id"] == SELLER
    data = seller_peers(SCOPE, second, SELLER)
    assert data["peer_count"] == 1 and {x["seller_id"] for x in data["rows"]} == {SELLER, second}
    assert data["comparison_seller_id"] == SELLER and "用户指定" in data["cohort_definition"]
    assert not business_view(data)["table"].empty


def test_incomplete_report_does_not_claim_complete_investigation():
    from seller_performance import render_performance

    profile = seller_profile(SCOPE, SELLER)
    text = render_performance({"T1": profile}, "partial")
    assert "调查尚未完成" in text and "和谁相比" not in text

import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
from agent_runtime.task_store import TaskStore
from data_tools import analyze
from investigation.bridge import synthesize
from investigation.scheduler import execute_plan
from mcp_bridge import connect, model_tools

SCOPE = {"start": "2016-09-04", "end": "2018-10-17", "state": "全部", "category": "全部", "min_orders": 100}


class NaturalWorker:
    def call(self, messages, job, *args, **kwargs):
        c = json.loads(messages[1]["content"])
        if c["observations"]:
            c["observations"]["A1"]
            return {
                "choices": [
                    {
                        "message": {
                            "content": c["scope"]["start"] + " 至 " + c["scope"]["end"] + "，已查询实际履约阶段数据。"
                        }
                    }
                ]
            }
        return {
            "choices": [
                {
                    "message": {
                        "tool_calls": [
                            {"function": {"name": "analyze_data", "arguments": json.dumps({"kind": "delivery"})}}
                        ]
                    }
                }
            ]
        }


def test_quarters_use_actual_windows_and_accept_normalized_year(tmp_path):
    nodes = [
        {
            "id": name,
            "agent": "fulfillment",
            "objective": "查询2017年" + name + "履约情况",
            "depends_on": [],
            "capabilities": ["delivery"],
            "evidence": ["delivery"],
            "window": {"start": start, "end": end},
        }
        for name, start, end in [("q1", "2017-01-01", "2017-03-31"), ("q2", "2017-04-01", "2017-06-30")]
    ]

    async def run():
        async with connect() as session:
            return await execute_plan(
                {"nodes": nodes},
                question="17年Q1和Q2的履约情况对比",
                scope=SCOPE,
                seller_id="",
                session=session,
                local_tools=await model_tools(session),
                client=NaturalWorker(),
                job="offline",
                store=TaskStore(tmp_path / "tasks.sqlite"),
            )

    result = asyncio.run(run())
    assert result["status"] == "completed", result
    counts = []
    for n in nodes:
        a = result["artifacts"][n["id"] + "/A1"]
        expected = analyze(dict(SCOPE, **n["window"]), kind="delivery")
        assert {key: value for key, value in a["result"].items() if key != "data_contract"} == expected
        assert a["result"]["data_contract"]["query_scope"] == expected["scope"]
        assert a["result"]["scope"]["start"] == n["window"]["start"]
        counts.append(a["result"]["rows"][0]["有效订单"])
    assert counts[0] != counts[1]
    print("Actual quarterly stage sample sizes:", counts)


def test_synthesis_allows_free_narrative_instead_of_typed_template():
    class Client:
        def call(self, messages, job, *args, **kwargs):
            assert args[1] is None
            return {
                "choices": [
                    {"message": {"content": "2017年第二季度延迟率较低；是否由商品结构变化导致，需要分层验证。[T1]"}}
                ]
            }

    outcome = {
        "plan": {
            "periods": {
                "current_start": "2017-04-01",
                "current_end": "2017-06-30",
                "reference_start": "2017-01-01",
                "reference_end": "2017-03-31",
            },
            "nodes": [],
        },
        "nodes": {},
        "gaps": [],
    }
    answer, _, meta = asyncio.run(
        synthesize(outcome, {}, {"T1": {"late_rate": 0.12}}, "17年Q1和Q2的履约情况对比", SCOPE, Client(), "offline")
    )
    assert "商品结构" in answer and meta["mode"] == "grounded_narrative"


def test_normal_boolean_conditions_and_stage_aggregates_are_allowed():
    from data_tools import query_sql

    result = query_sql(
        SCOPE,
        "SELECT COUNT(*) AS orders, MEDIAN(delivery_days) AS median_days FROM orders WHERE purchased_at >= '2017-01-01' AND purchased_at < '2017-04-01' AND (order_status = 'delivered' OR delivery_days IS NOT NULL)",
    )
    assert result["rows"][0]["orders"] > 0


def test_standard_half_up_rounding_is_not_mistaken_for_fabrication():
    from answer_validation import verify_answer

    verify_answer("中位数0.0102天。[T1]", {"T1": {"median": 0.01015}})


def test_intermediate_numeric_warning_does_not_discard_actual_evidence():
    from investigation.worker import check_completion

    task = {
        "scope": SCOPE,
        "seller_id": "",
        "question": "季度履约",
        "node": {"evidence": ["delivery"], "objective": "季度对比"},
    }
    artifacts = {"A1": {"scope": SCOPE, "seller_id": "", "result": {"intent": "delivery", "rows": [{"orders": 4935}]}}}
    result = check_completion(
        task, artifacts, {"artifact_ids": ["A1"], "summary": "约4900单，待协调器核对精确数值。", "open_questions": []}
    )
    assert result["summary_validation_warnings"] and result["artifact_ids"] == ["A1"]


def test_period_math_is_sourced_and_does_not_mix_stages():
    from investigation.derived import period_differences

    a = {
        "intent": "delivery",
        "scope": dict(SCOPE, start="2017-01-01", end="2017-03-31"),
        "rows": [{"阶段": "下单到送达", "中位数（天）": 10.650486}],
    }
    b = {
        "intent": "delivery",
        "scope": dict(SCOPE, start="2017-04-01", end="2017-06-30"),
        "rows": [{"阶段": "下单到送达", "中位数（天）": 10.836065}, {"阶段": "审批", "中位数（天）": 1.8}],
    }
    derived = period_differences({"T1": a, "T2": b})
    assert len(derived["rows"]) == 1 and abs(derived["rows"][0]["difference"] - 0.185579) < 1e-8
    from answer_validation import verify_answer

    verify_answer("全程中位数增加0.19天。[T3]", {"T1": a, "T2": b, "T3": derived})


def test_top_level_population_change_is_also_recomputable():
    from answer_validation import verify_answer
    from investigation.derived import period_differences

    data = {
        "T1": {
            "intent": "delivery",
            "scope": dict(SCOPE, start="2017-01-01", end="2017-03-31"),
            "population_orders": 5262,
            "rows": [],
        },
        "T2": {
            "intent": "delivery",
            "scope": dict(SCOPE, start="2017-04-01", end="2017-06-30"),
            "population_orders": 9349,
            "rows": [],
        },
    }
    data["T3"] = period_differences(data)
    assert data["T3"]["rows"][0]["reference_path"] == ["population_orders"]
    verify_answer("范围订单量增加77.7%。[T3]", data)


def test_negated_statistical_claim_is_not_blocked_as_an_assertion():
    import pytest
    from answer_validation import verify_answer

    verify_answer("尚未进行统计显著性检验，不据此判断因果。", {})
    with pytest.raises(ValueError):
        verify_answer("结果统计显著。", {})


def test_review_timeout_does_not_erase_verified_narrative():
    from llm_runtime import ModelError

    class Client:
        def call(self, messages, *args, **kwargs):
            if "draft" in json.loads(messages[1]["content"]):
                raise ModelError("review timeout")
            return {"choices": [{"message": {"content": "全程中位数10.65天。[T1]"}}]}

    outcome = {"plan": {"nodes": []}, "nodes": {}, "gaps": []}
    answer, _, meta = asyncio.run(
        synthesize(outcome, {}, {"T1": {"median": 10.65}}, "时效", SCOPE, Client(), "offline", review=True)
    )
    assert "10.65" in answer and meta["business_review"] is False and meta["review_note"] == "review timeout"

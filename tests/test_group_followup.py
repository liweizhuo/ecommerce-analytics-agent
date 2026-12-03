import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import pytest
from conversation_context import apply_plan, remember_ranking
from data_tools import analyze
from llm_runtime import Settings, UsageStore
from unified_agent import new_state, run

SCOPE = {"start": "2016-09-04", "end": "2018-10-17", "state": "全部", "category": "全部", "min_orders": 100}


def ranked_state():
    state = new_state(SCOPE)
    ranking = analyze(SCOPE, kind="ranking", group="seller", metric="orders", limit=5)
    remember_ranking(state, ranking, "哪些商家的订单最多")
    state["last_observation"] = ranking
    state["recent_questions"] = ["哪些商家的订单最多"]
    return state


class GroupModel:
    def call(self, messages, job, phase, tools=None, **kwargs):
        c = json.loads(messages[1]["content"])
        if "observations" not in c:
            name = "plan_analysis"
            args = {"kind": "performance", "target_ref": "all", "reason": "继承最近商家排名，分析整组商家的经营特征。"}
        elif not c["observations"]:
            ids = c["analysis_plan"]["target_seller_ids"]
            assert len(ids) == 5 and not c["focus_seller"]
            ids_sql = ",".join("'" + sid + "'" for sid in ids)
            name = "readonly_sql"
            args = {
                "sql": "SELECT single_seller_id AS seller_id, COUNT(*) AS orders, COUNT(DISTINCT customer_unique_id) AS buyers, COUNT(DISTINCT DATE_TRUNC('month',purchased_at)) AS active_months FROM orders WHERE seller_count=1 AND single_seller_id IN ("
                + ids_sql
                + ") GROUP BY single_seller_id ORDER BY orders DESC"
            }
        else:
            return {
                "choices": [
                    {
                        "message": {
                            "content": "这些商家可以从经营月份与买家覆盖进一步对照，订单规模本身不证明营销效果。[T1]"
                        }
                    }
                ]
            }
        return {"choices": [{"message": {"tool_calls": [{"function": {"name": name, "arguments": json.dumps(args)}}]}}]}


@pytest.mark.parametrize("question", ["分析一下", "分析一下这些商家为什么订单多"])
def test_collective_followup_queries_actual_ranked_group(tmp_path, question):
    state = ranked_state()
    result, _ = asyncio.run(
        run(
            question,
            state,
            client=GroupModel(),
            settings=Settings("fake", "https://dashscope.aliyuncs.com/compatible-mode/v1", "configured-model"),
            store=UsageStore(tmp_path / "usage.sqlite"),
        )
    )
    assert result["status"] == "complete", result
    assert result["analysis_plan"]["target_ref"] == "all"
    assert result["trace"][1]["tool"] == "readonly_sql"
    assert {row["seller_id"] for row in result["evidence"]["T1"]["rows"]} == {
        x["seller_id"] for x in state["entity_context"]["objects"]
    }
    assert "需要澄清用户" not in result["answer"] and "用户说" not in result["answer"]


def test_clarification_displays_user_question_not_internal_reason(tmp_path):
    class Model:
        def call(self, *args, **kwargs):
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
                                                "reason": "用户使用单数指代但存在多个候选，需要澄清。",
                                                "clarification_question": "你指排名第一还是第二的商家？",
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
            ranked_state(),
            client=Model(),
            settings=Settings("fake", "https://dashscope.aliyuncs.com/compatible-mode/v1", "configured-model"),
            store=UsageStore(tmp_path / "usage.sqlite"),
        )
    )
    assert result["answer"] == "你指排名第一还是第二的商家？"


def test_group_target_keeps_real_ids_without_selecting_first():
    state = ranked_state()
    plan = apply_plan(state, {"kind": "performance", "target_ref": "all", "reason": "分析整组"})
    assert len(plan["target_seller_ids"]) == 5 and state["seller_id"] == ""


def test_failed_query_can_be_corrected_without_ending_followup(tmp_path):
    class CorrectingModel(GroupModel):
        def __init__(self):
            self.failed_attempts = 0

        def call(self, messages, *args, **kwargs):
            c = json.loads(messages[1]["content"])
            if "observations" in c and not c["observations"] and self.failed_attempts < 2:
                if self.failed_attempts:
                    assert c["tool_feedback"][-1]["error"]
                self.failed_attempts += 1
                return {
                    "choices": [
                        {
                            "message": {
                                "tool_calls": [
                                    {
                                        "function": {
                                            "name": "readonly_sql",
                                            "arguments": json.dumps(
                                                {"sql": "SELECT definitely_missing_column FROM orders"}
                                            ),
                                        }
                                    }
                                ]
                            }
                        }
                    ]
                }
            return super().call(messages, *args, **kwargs)

    result, _ = asyncio.run(
        run(
            "分析一下这些商家为什么订单多",
            ranked_state(),
            client=CorrectingModel(),
            settings=Settings("fake", "https://dashscope.aliyuncs.com/compatible-mode/v1", "configured-model"),
            store=UsageStore(tmp_path / "usage.sqlite"),
        )
    )
    assert result["status"] == "complete", result
    assert any(t.get("reused_request") for t in result["trace"])
    assert len(result["evidence"]["T1"]["rows"]) == 5


def test_group_tool_uses_order_grain_and_complete_fields():
    from seller_performance import seller_group_profile, seller_profile
    from unified_agent import compact

    state = ranked_state()
    ids = [x["seller_id"] for x in state["entity_context"]["objects"]]
    result = seller_group_profile(SCOPE, ids)
    assert len(result["rows"]) == 5 and result["rows"][0]["orders"] == 1823
    for row in result["rows"]:
        expected = seller_profile(SCOPE, row["seller_id"])["summary"]
        assert row["orders"] == expected["orders"] and row["buyers"] == expected["buyers"]
        assert row["observed_months"] == expected["observed_months"]
    assert compact(result)["rows"] == result["rows"]
    assert (
        compact({"sql": "SELECT", "rows": [{"seller_id": ids[0], "orders": 1823, "products": 255}]})["rows"][0][
            "products"
        ]
        == 255
    )


def test_group_evidence_displays_business_columns():
    from evidence_view import business_view
    from seller_performance import seller_group_profile

    ids = [x["seller_id"] for x in ranked_state()["entity_context"]["objects"]]
    view = business_view(seller_group_profile(SCOPE, ids))
    assert view["table"].iloc[0]["订单数"] == 1823
    assert "有成交月份数" in view["table"] and len(view["more"]) == 8


def test_budgeted_tool_loop_can_still_summarize_existing_evidence(tmp_path):
    from llm_runtime import BudgetError

    class Model(GroupModel):
        def call(self, messages, job, phase, tools=None, **kwargs):
            c = json.loads(messages[1]["content"])
            if tools is None:
                return {
                    "choices": [
                        {"message": {"content": "这些商家的经营月份与买家覆盖已有数据，可据此比较经营特征。[T1]"}}
                    ]
                }
            if c.get("observations"):
                raise BudgetError("本问题预计用量超出预算，已停止后续调用。")
            return super().call(messages, job, phase, tools, **kwargs)

    result, _ = asyncio.run(
        run(
            "分析一下这些商家为什么订单多",
            ranked_state(),
            policy=dict(__import__("llm_runtime").read_policy(), daily_token_budget=1000000),
            client=Model(),
            settings=Settings("fake", "https://dashscope.aliyuncs.com/compatible-mode/v1", "configured-model"),
            store=UsageStore(tmp_path / "usage.sqlite"),
        )
    )
    assert result["status"] == "partial" and result["answer_method"] == "budgeted_evidence_synthesis"
    assert "经营特征" in result["answer"] and result["evidence"]


def test_descriptive_difference_is_not_a_statistical_test_claim():
    from answer_validation import verify_answer

    verify_answer("观察订单数显著高于基准，但没有据此证明因果。", {})


def test_no_query_budget_still_returns_actual_group_facts(tmp_path):
    from llm_runtime import BudgetError

    class Model(GroupModel):
        def call(self, messages, *args, **kwargs):
            if "observations" in json.loads(messages[1]["content"]):
                raise BudgetError("local budget unavailable")
            return super().call(messages, *args, **kwargs)

    result, _ = asyncio.run(
        run(
            "分析一下这些商家为什么订单多",
            ranked_state(),
            policy=dict(__import__("llm_runtime").read_policy(), daily_token_budget=1000000),
            client=Model(),
            settings=Settings("fake", "https://dashscope.aliyuncs.com/compatible-mode/v1", "configured-model"),
            store=UsageStore(tmp_path / "usage.sqlite"),
        )
    )
    assert result["evidence"]["T1"]["kind"] == "seller_group_profile"
    assert "观察买家覆盖" in result["answer"] and "1,823" in result["answer"]
    assert "需要澄清" not in result["answer"] and "查询结果已保留" not in result["answer"]

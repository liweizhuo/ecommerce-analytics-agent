"""只核对事实，不用分析路径或完成模板阻断有效回答。"""

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import pytest
from agent_runtime.completion import validate_completion
from answer_validation import verify_answer

SCOPE = {"start": "2017-01-01", "end": "2017-12-31", "category": "全部", "state": "全部", "min_orders": 100}


def test_partial_dimensions_are_delivery_gaps_not_rejection():
    task = {"scope": SCOPE, "seller_id": "", "metric": "orders", "dimensions": ["state", "product"]}
    artifacts = {
        "A1": {
            "scope": SCOPE,
            "arguments": {},
            "result": {
                "kind": "change_contributions",
                "available": True,
                "metric": "orders",
                "dimension": "state",
                "reconciliation": {"passed": True},
            },
        }
    }
    result = validate_completion(task, artifacts, {"artifact_ids": ["A1"]})
    assert result["covered_dimensions"] == ["state"] and result["uncovered_dimensions"] == ["product"]


def test_unavailable_peer_does_not_reject_own_verified_profile():
    task = {"task_type": "performance", "scope": SCOPE, "seller_id": "a" * 32}
    profile = {
        "kind": "seller_profile",
        "available": True,
        "scope": SCOPE,
        "seller_id": "a" * 32,
        "metric": "orders",
        "summary": {"orders": 12},
        "categories": {"passed": True, "sum": 12},
        "products": {"passed": True, "sum": 12},
    }
    result = validate_completion(
        task,
        {"A1": {"scope": SCOPE, "arguments": {"seller_id": "a" * 32}, "result": profile}},
        {"artifact_ids": ["A1"]},
    )
    assert result["unavailable_methods"] == ["seller_peers"]


def test_period_warning_does_not_replace_the_whole_analysis():
    from assistant_reporting import blocked_period_answer

    evidence = {
        "T1": {
            "kind": "period_check",
            "comparison_allowed": False,
            "rows": [{"orders": 12}],
            "issues": ["期间覆盖不完整"],
        }
    }
    assert blocked_period_answer(evidence) is None


def test_explaining_scope_negatively_is_not_blacklisted():
    evidence = {"T1": {"intent": "summary", "rows": [{"orders": 12}], "scope": {"min_orders": 100}}}
    assert verify_answer("本统计不按满足最小订单数的商家集合筛选，当前12单。[T1]", evidence)
    with pytest.raises(ValueError):
        verify_answer("当前99999单。[T1]", evidence)


def test_legacy_worker_accepts_natural_summary_after_real_evidence(tmp_path):
    import json

    from agent_runtime.definitions import AgentDefinition
    from agent_runtime.runner import run_agent
    from agent_runtime.task_store import TaskStore
    from llm_runtime import ROOT, UsageStore

    class Model:
        def call(self, messages, *args, **kwargs):
            context = json.loads(messages[1]["content"])
            if context["artifacts"]:
                return {"choices": [{"message": {"content": "可以从实际地区差异进一步解释经营变化。"}}]}
            return {
                "choices": [
                    {
                        "message": {
                            "tool_calls": [
                                {
                                    "function": {
                                        "name": "change_contributions",
                                        "arguments": json.dumps({"dimension": "state"}),
                                    }
                                }
                            ]
                        }
                    }
                ]
            }

    task = {
        "question": "分析健康美容经营变化",
        "scope": {**SCOPE, "start": "2016-09-04", "end": "2018-10-17", "category": "health_beauty"},
        "current_start": "2018-01-01",
        "current_end": "2018-10-17",
        "reference_start": "2017-01-01",
        "reference_end": "2017-12-31",
        "metric": "orders",
        "dimensions": ["state", "customer_type"],
    }
    result = asyncio.run(
        run_agent(
            AgentDefinition.load(ROOT / "configs/agents/business-decomposition.md"),
            task,
            client=Model(),
            usage=UsageStore(tmp_path / "usage.sqlite"),
            store=TaskStore(tmp_path / "tasks.sqlite"),
        )
    )
    assert result["status"] == "completed" and len(result["artifacts"]) == 1
    assert result["completion"]["uncovered_dimensions"] == ["customer_type"]
    assert result["analysis"]


def test_professional_summary_has_no_arbitrary_character_gate():
    from investigation.worker import check_completion

    task = {"scope": SCOPE, "seller_id": "", "question": "分析经营情况", "node": {"evidence": ["summary"]}}
    artifacts = {
        "A1": {
            "scope": SCOPE,
            "seller_id": "",
            "result": {"kind": "data", "intent": "summary", "scope": SCOPE, "rows": [{"orders": 12}]},
        }
    }
    text = "可以从实际客户结构和商品构成继续解释，相关线索值得比较。" * 80
    result = check_completion(task, artifacts, {"artifact_ids": ["A1"], "summary": text, "open_questions": []})
    assert result["summary"] == text


def test_qualitative_advice_without_figures_is_not_replaced_and_cache_keeps_it(tmp_path):
    import json

    from llm_runtime import Settings, UsageStore
    from unified_agent import new_state, run

    class Model:
        calls = 0

        def call(self, *args, **kwargs):
            self.calls += 1
            return {
                "choices": [{"message": {"content": "可以优先比较商品结构与地区覆盖，再结合顾客反馈提出改善建议。"}}]
            }

    model = Model()
    usage = UsageStore(tmp_path / "usage.sqlite")
    kwargs = {"settings": Settings("offline", "https://offline.invalid", "offline"), "store": usage, "client": model}
    first, state = asyncio.run(run("经营分析可以从哪些角度开展？", new_state(SCOPE), **kwargs))
    assert first["answer"].startswith("可以优先比较") and not first["evidence"]
    again, _ = asyncio.run(run("经营分析可以从哪些角度开展？", json.loads(json.dumps(state)), **kwargs))
    assert again["cache_hit"] and again["answer"] == first["answer"] and model.calls == 1


def test_figures_without_evidence_still_use_grounded_fallback(tmp_path):
    from llm_runtime import Settings, UsageStore
    from unified_agent import new_state, run

    class Model:
        def call(self, *args, **kwargs):
            return {"choices": [{"message": {"content": "当前订单有99999单。"}}]}

    result, _ = asyncio.run(
        run(
            "给我经营建议",
            new_state(SCOPE),
            settings=Settings("offline", "https://offline.invalid", "offline"),
            store=UsageStore(tmp_path / "usage.sqlite"),
            client=Model(),
        )
    )
    assert "99999" not in result["answer"] and "尚未获得" in result["answer"]

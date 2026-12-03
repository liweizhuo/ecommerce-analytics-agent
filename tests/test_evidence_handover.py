"""Execution handover regressions; no model or external network is needed."""

import copy
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
from answer_validation import verify_answer
from investigation.worker import check_completion

SCOPE = {"start": "2017-01-01", "end": "2017-12-31", "category": "全部", "state": "全部", "min_orders": 100}
EVIDENCE = {"T1": {"rows": [{"seller": "甲", "orders": 10}, {"seller": "乙", "orders": 20}]}}


def test_existing_number_cannot_be_assigned_to_another_entity():
    with pytest.raises(ValueError, match="对象|指标"):
        verify_answer("商家甲有20单。[T1]", EVIDENCE)


def test_correct_entity_value_and_hypothesis_survive():
    assert verify_answer("商家甲有10单。[T1]，可能与商品覆盖有关。", EVIDENCE)


def test_explicit_reference_cannot_borrow_number_from_other_result():
    with pytest.raises(ValueError):
        verify_answer("订单20单。[T1]", {"T1": {"orders": 10}, "T2": {"orders": 20}})


def test_table_value_is_bound_to_row_entity():
    with pytest.raises(ValueError, match="对象|指标"):
        verify_answer("| 商家 | 订单数 |\n|---|---:|\n|甲|20|\n|乙|10|\n[T1]", EVIDENCE)


def test_unique_short_identifier_is_not_a_business_number():
    assert verify_answer(
        "商家6560...有10单。[T1]", {"T1": {"rows": [{"seller_id": "6560211a19b47992c3666cc44a7e94c0", "orders": 10}]}}
    )


def test_dependency_only_delivery_preserves_original_scope():
    task = {"scope": SCOPE, "seller_id": "", "node": {"evidence": ["summary"]}, "question": "综合前置发现"}
    artifact = {"scope": SCOPE, "seller_id": "", "result": {"intent": "summary", "scope": SCOPE, "orders": 10}}
    result = check_completion(
        task,
        {},
        {"artifact_ids": ["up/A1"], "summary": "现有订单10单，可能与覆盖有关。", "open_questions": []},
        {"up/A1": artifact},
    )
    assert result["artifact_ids"] == ["up/A1"]
    changed = copy.deepcopy(artifact)
    changed["scope"]["category"] = "baby"
    with pytest.raises(ValueError, match="范围"):
        check_completion(
            task, {}, {"artifact_ids": ["up/A1"], "summary": "综合发现", "open_questions": []}, {"up/A1": changed}
        )


def test_duplicate_feedback_points_to_original_evidence_not_previous_warning():
    from execution_feedback import repeat_feedback

    trace = [
        {
            "tool": "readonly_sql",
            "arguments": {"sql": "SELECT 1"},
            "scope": SCOPE,
            "evidence_id": "T1",
            "transport": "mcp-stdio",
        },
        {
            "tool": "readonly_sql",
            "arguments": {"sql": "SELECT 1"},
            "scope": SCOPE,
            "error": "previous warning",
            "reused_request": True,
            "transport": "host-feedback",
        },
    ]
    result = repeat_feedback(trace, "readonly_sql", {"sql": "SELECT 1"}, SCOPE)
    assert result["evidence_id"] == "T1" and result["status"] == "reused_success"
    assert "previous warning" not in str(result)


def test_context_reports_progress_and_does_not_modify_saved_evidence():
    from assistant_context import build_model_context, new_state

    state = new_state(SCOPE)
    original = copy.deepcopy(EVIDENCE)
    context = build_model_context("分析原因", state, EVIDENCE, [], {"sql_tables": {}, "definitions": {}}, None)
    assert context["investigation_progress"]["available_sources"] == ["T1"]
    assert EVIDENCE == original


def test_local_repair_checks_table_row_before_splitting_cells():
    from answer_repair import repair_answer_locally

    answer = "商品覆盖可能是原因。\n| 商家 | 订单数 |\n|---|---:|\n|甲|20|\n|乙|10|\n[T1]"
    result = repair_answer_locally(answer, EVIDENCE)
    assert result.issues and "商品覆盖可能是原因" in result.answer
    assert "|甲|20|" not in result.answer


def test_repair_adds_only_unambiguous_single_source_reference():
    from answer_repair import repair_answer_locally

    result = repair_answer_locally("商家甲有10单，可能与覆盖有关。", EVIDENCE)
    assert "[T1]" in result.answer


def test_sql_preview_explicitly_marks_unseen_rows():
    from assistant_reporting import compact

    result = compact({"sql": "SELECT orders FROM orders", "rows": [{"orders": i} for i in range(30)]})
    assert result["row_count"] == 30 and result["preview_row_count"] == 25 and result["has_more_rows"]


def test_worker_reads_dependency_and_finishes_without_another_query(tmp_path):
    import asyncio
    import json

    from agent_runtime.task_store import TaskStore
    from investigation.worker import run_worker

    class Model:
        calls = 0

        def call(self, messages, *args, **kwargs):
            self.calls += 1
            if self.calls == 1:
                return {
                    "choices": [
                        {
                            "message": {
                                "tool_calls": [
                                    {
                                        "function": {
                                            "name": "read_evidence",
                                            "arguments": json.dumps({"reference": "up/A1"}),
                                        }
                                    }
                                ]
                            }
                        }
                    ]
                }
            return {"choices": [{"message": {"content": "现有10单，商品覆盖可能影响订单规模。"}}]}

    model = Model()
    node = {
        "id": "supply",
        "agent": "supply",
        "objective": "综合商品覆盖",
        "depends_on": ["up"],
        "capabilities": ["metrics"],
        "evidence": ["summary"],
    }
    task = {
        "parent_id": "offline",
        "scope": SCOPE,
        "seller_id": "",
        "node": node,
        "question": "分析原因",
        "periods": None,
        "business": {},
    }
    upstream = {
        "up/A1": {
            "scope": SCOPE,
            "seller_id": "",
            "tool": "analyze_data",
            "result": {"intent": "summary", "orders": 10},
        }
    }
    tool = {
        "type": "function",
        "function": {"name": "analyze_data", "parameters": {"type": "object", "properties": {}}},
    }
    result = asyncio.run(
        run_worker(
            task,
            session=None,
            local_tools=[tool],
            client=model,
            job="offline",
            store=TaskStore(tmp_path / "tasks.sqlite"),
            upstream=upstream,
        )
    )
    assert result["completion"]["artifact_ids"] == ["up/A1"] and not result["artifacts"]
    assert result["handoff"]["source_ids"] == ["up/A1"] and model.calls == 2


def test_compared_threshold_is_checked_against_actual_orders():
    from answer_validation import verify_answer

    evidence = {"T1": {"rows": [{"seller": "甲", "orders": 1823}, {"seller": "乙", "orders": 1707}]}}
    assert verify_answer("这些商家订单量均在1,000单以上。[T1]", evidence)
    with pytest.raises(ValueError):
        verify_answer("这些商家订单量均在9,999单以上。[T1]", evidence)

"""局部数据校验失败不能抹掉有效分析；使用固定模型替身，不访问外部模型。"""

import asyncio
import copy
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
import unified_agent
from llm_runtime import Settings, UsageStore, read_policy
from test_evidence_trust import SCOPE, tool
from test_evidence_trust import local_tools as local_tools
from unified_agent import new_state, run

PID = "a" * 32
EVIDENCE = {"scope": SCOPE, "rows": [{"product_id": PID, "orders": 467, "amount": 43025.56}]}
ANALYSIS = "价格竞争力可能影响销量，还需结合流量和活动验证。"
DRAFT = (
    "## 商品表现\n| 商品 | 订单数 | 金额 |\n|---|---:|---:|\n| "
    + PID
    + " | 467 | 43025.56 |\n\n"
    + ANALYSIS
    + "\n客单价约92 BRL。[T1]"
)


class Model:
    def __init__(self, draft=DRAFT):
        self.draft = draft
        self.calls = 0

    def call(self, messages, *args, **kwargs):
        self.calls += 1
        context = json.loads(messages[1]["content"])
        if "repair_items" in context:
            message = {
                "content": json.dumps(
                    {
                        "replacements": [
                            {"id": item["id"], "text": "该派生指标需另行核算。"} for item in context["repair_items"]
                        ]
                    },
                    ensure_ascii=False,
                )
            }
        elif not context["observations"]:
            message = tool("analyze_data", {"kind": "summary"})
        else:
            message = {"content": self.draft}
        return {"choices": [{"message": message}]}


@pytest.fixture
def product_data(local_tools, monkeypatch):
    async def query(session, name, args, scope):
        return {"definitions": {}, "sql_tables": {}} if name == "describe_data" else copy.deepcopy(EVIDENCE)

    monkeypatch.setattr(unified_agent, "call", query)


def ask(tmp_path, model, state=None, store=None):
    return asyncio.run(
        run(
            "为什么这些产品卖得好",
            state or new_state(SCOPE),
            client=model,
            settings=Settings("fake", "https://offline.invalid", "test"),
            policy=read_policy(),
            store=store or UsageStore(tmp_path / "usage.sqlite"),
        )
    )


def test_invalid_derived_number_keeps_table_and_valid_analysis(tmp_path, product_data):
    result, _ = ask(tmp_path, Model())
    assert ANALYSIS in result["answer"] and PID in result["answer"] and "43025.56" in result["answer"]
    assert "约92" not in result["answer"] and "查询结果已保留" not in result["answer"]


def test_cached_answer_keeps_repaired_analysis_and_costs_no_new_call(tmp_path, product_data):
    store = UsageStore(tmp_path / "cache.sqlite")
    model = Model()
    first, state = ask(tmp_path, model, store=store)
    count = model.calls
    state = json.loads(json.dumps(state))
    second, _ = ask(tmp_path, model, state=state, store=store)
    assert second["cache_hit"] and second["tokens"] == 0 and model.calls == count
    assert ANALYSIS in first["answer"] and ANALYSIS in second["answer"]


def test_missing_inline_citation_does_not_erase_valid_analysis(tmp_path, product_data):
    result, _ = ask(tmp_path, Model("商品订单467单。" + ANALYSIS))
    assert ANALYSIS in result["answer"] and "467" in result["answer"]


def test_bad_cell_does_not_drop_other_cells_or_analysis(tmp_path, product_data):
    draft = DRAFT.replace("43025.56 |", "999999999 |")
    result, _ = ask(tmp_path, Model(draft))
    assert PID in result["answer"] and "467" in result["answer"] and ANALYSIS in result["answer"]
    assert "999999999" not in result["answer"]


def test_local_only_correction_keeps_analysis_and_only_marks_bad_cell():
    from answer_repair import repair_answer_locally

    repaired = repair_answer_locally(DRAFT.replace("43025.56 |", "999999999 |"), {"T1": EVIDENCE})
    assert ANALYSIS in repaired.answer and PID in repaired.answer and "467" in repaired.answer
    assert "999999999" not in repaired.answer and "需核对" in repaired.answer
    assert repaired.repair_attempts == 0


def test_unrequested_edits_and_new_bad_numbers_are_not_accepted(tmp_path, product_data):
    class Hostile(Model):
        def call(self, messages, *args, **kwargs):
            context = json.loads(messages[1]["content"])
            if "repair_items" not in context:
                return super().call(messages, *args, **kwargs)
            return {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "replacements": [
                                        {"id": context["repair_items"][0]["id"], "text": "新的错误999999999999单。"},
                                        {"id": "not_requested", "text": "删除全部分析"},
                                    ]
                                },
                                ensure_ascii=False,
                            )
                        }
                    }
                ]
            }

    result, _ = ask(tmp_path, Hostile())
    assert ANALYSIS in result["answer"] and PID in result["answer"]
    assert "999999999999" not in result["answer"] and "删除全部分析" not in result["answer"]


def test_qualitative_explanation_without_field_reference_is_preserved():
    from answer_repair import repair_answer_locally

    explanation = "价格竞争力、需求覆盖和营销投入都可能影响销量，这些解释需要后续验证。"
    repaired = repair_answer_locally(explanation, {"T1": EVIDENCE})
    assert repaired.answer == explanation and not repaired.issues


def test_unknown_references_are_removed_locally_not_assigned_to_all_evidence():
    from answer_repair import repair_answer_locally

    repaired = repair_answer_locally("订单467单。[T9]\n" + ANALYSIS, {"T1": EVIDENCE})
    assert ANALYSIS in repaired.answer and "467" in repaired.answer and "T9" not in repaired.answer
    assert "[T1]" not in repaired.answer


def test_standard_reference_punctuation_is_normalized_without_inventing_sources():
    from answer_repair import repair_answer_locally

    result = repair_answer_locally("订单467单。（T1）" + ANALYSIS, {"T1": EVIDENCE})
    assert "[T1]" in result.answer and ANALYSIS in result.answer and not result.issues


def test_history_display_restores_analysis_without_mutating_stored_history():
    from studio_backend import StudioService

    state = {
        "history": [
            {
                "question": "商品表现",
                "answer": "查询结果已保留，请查看数据依据。[T1]",
                "draft_answer": DRAFT,
                "answer_repaired_locally": True,
                "evidence": {"T1": EVIDENCE},
            }
        ]
    }
    original = copy.deepcopy(state)
    displayed = StudioService.display_state(state)
    assert ANALYSIS in displayed["history"][0]["answer"] and PID in displayed["history"][0]["answer"]
    assert state == original and displayed["history"][0]["evidence"] == state["history"][0]["evidence"]


def test_group_fallback_derivatives_are_registered_in_the_same_evidence():
    from answer_validation import verify_answer
    from seller_performance import render_group_performance, seller_group_profile
    from test_evidence_trust import IDS

    data = seller_group_profile(dict(SCOPE, category="全部"), IDS)
    assert "selected_medians" in data and data["seller_count"] == len(IDS)
    assert verify_answer(render_group_performance(data), {"T1": data})


def test_exhausted_repair_response_cannot_hang_or_erase_analysis():
    from answer_repair import repair_answer

    class Exhausted:
        def call(self, *args, **kwargs):
            raise StopIteration

    result = asyncio.run(
        asyncio.wait_for(repair_answer(DRAFT, {"T1": EVIDENCE}, "商品表现", Exhausted(), "offline"), timeout=5)
    )
    assert ANALYSIS in result.answer and PID in result.answer and result.repair_error == "ValueError"


def test_bad_number_inside_sentence_keeps_neighboring_analysis_clauses():
    from answer_repair import repair_answer_locally

    text = "订单467单领先，价格竞争力可能影响销量，但客单价约92BRL。[T1]"
    result = repair_answer_locally(text, {"T1": EVIDENCE})
    assert "订单467单领先" in result.answer and "价格竞争力可能影响销量" in result.answer
    assert "92" not in result.answer


def test_disabled_model_repair_preserves_analysis_without_any_call(monkeypatch):
    import answer_repair as repair
    from answer_repair import repair_answer

    monkeypatch.setattr(repair, "answer_repair_attempts", lambda: 0)

    class Never:
        def call(self, *args, **kwargs):
            raise AssertionError("修正次数设0不能调用模型")

    result = asyncio.run(repair_answer(DRAFT, {"T1": EVIDENCE}, "商品分析", Never(), "offline"))
    assert ANALYSIS in result.answer and PID in result.answer and result.repair_attempts == 0


def test_repair_budget_exhaustion_is_local_not_whole_answer_downgrade():
    from answer_repair import repair_answer
    from llm_runtime import BudgetError

    class Unavailable:
        def call(self, *args, **kwargs):
            raise BudgetError("当前修正额度不足")

    result = asyncio.run(repair_answer(DRAFT, {"T1": EVIDENCE}, "商品分析", Unavailable(), "offline"))
    assert ANALYSIS in result.answer and PID in result.answer and "92" not in result.answer
    assert result.repair_attempts == 1 and result.repair_error == "BudgetError"

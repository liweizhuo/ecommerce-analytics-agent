"""Data meaning regressions; values alone do not establish comparable populations."""

import asyncio
import copy
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
SCOPE = {"start": "2017-01-01", "end": "2017-12-31", "state": "全部", "category": "全部", "min_orders": 100}
SQL = "SELECT i.seller_id, i.category, COUNT(DISTINCT o.order_id) AS orders FROM items i JOIN orders o ON i.order_id=o.order_id GROUP BY i.seller_id,i.category"


def contracts(sql=SQL):
    from data_contracts import describe_result

    profile = describe_result(
        "seller_group_profile",
        {},
        {"kind": "seller_group_profile", "scope": SCOPE, "rows": [{"seller_id": "seller-a", "orders": 1369}]},
        SCOPE,
    )
    query = describe_result(
        "readonly_sql",
        {"sql": sql},
        {"sql": sql, "scope": SCOPE, "rows": [{"seller_id": "seller-a", "category": "garden_tools", "orders": 1378}]},
        SCOPE,
    )
    return profile, query


def test_live_failure_has_different_order_attribution():
    profile, query = contracts()
    assert profile["population"]["order_attribution"] == "single_seller"
    assert query["population"]["order_attribution"] == "seller_item_participation"


def test_cross_population_share_is_rejected_before_division():
    from data_contracts import comparison

    profile, query = contracts()
    result = comparison(query, profile, "orders")
    assert result["compatible"] is False and "order_attribution" in result["differences"]


def test_same_contract_can_be_compared_without_changing_analysis():
    from data_contracts import comparison

    profile, _ = contracts()
    assert comparison(profile, copy.deepcopy(profile), "orders")["compatible"]


def test_count_items_is_not_relabelled_as_orders():
    from data_contracts import describe_result

    result = describe_result("readonly_sql", {}, {"sql": "SELECT COUNT(*) AS orders FROM items", "scope": SCOPE}, SCOPE)
    assert result["metrics"]["orders"]["unit"] == "item_rows"


def test_alias_does_not_override_actual_metric_expression():
    from data_contracts import describe_result

    result = describe_result(
        "readonly_sql", {}, {"sql": "SELECT AVG(price) AS orders FROM items", "scope": SCOPE}, SCOPE
    )
    assert result["metrics"]["orders"]["unit"] == "BRL"


def test_complex_lineage_is_unknown_not_guessed():
    from data_contracts import describe_result

    result = describe_result(
        "readonly_sql",
        {},
        {"sql": "WITH x AS (SELECT * FROM items) SELECT COUNT(*) AS orders FROM x", "scope": SCOPE},
        SCOPE,
    )
    assert result["semantics_verified"] is False


def test_comparison_does_not_silently_align_different_periods():
    from data_contracts import comparison

    profile, _ = contracts()
    changed = copy.deepcopy(profile)
    changed["query_scope"]["end"] = "2017-06-30"
    result = comparison(profile, changed, "orders")
    assert not result["compatible"] and "query_scope" in result["differences"]


def test_mcp_output_keeps_values_and_adds_contract():
    from mcp_bridge import _call_raw

    original = {"kind": "seller_group_profile", "scope": SCOPE, "rows": [{"seller_id": "seller-a", "orders": 1369}]}

    class Session:
        async def call_tool(self, *args, **kwargs):
            return SimpleNamespace(isError=False, structuredContent=copy.deepcopy(original))

    result = asyncio.run(_call_raw(Session(), "seller_group_profile", {}, SCOPE))
    assert result["rows"] == original["rows"] and "data_contract" in result
    assert "data_contract" not in original


def test_model_context_exposes_source_compatibility_without_mutating_evidence():
    from assistant_context import build_model_context, new_state

    evidence = {"T1": {"kind": "seller_group_profile", "scope": SCOPE}, "T2": {"sql": SQL, "scope": SCOPE}}
    original = copy.deepcopy(evidence)
    result = build_model_context(
        "分析这些商家", new_state(SCOPE), evidence, [], {"definitions": {}, "sql_tables": {}}, None
    )
    assert result["evidence_context"]["sources"]["T1"]["population"]["order_attribution"] == "single_seller"
    assert result["evidence_context"]["incompatible_pairs"]
    assert evidence == original


def test_live_1369_and_1378_cannot_generate_a_share():
    from data_contracts import calculate_relation

    evidence = {
        "T1": {"kind": "seller_group_profile", "scope": SCOPE, "rows": [{"seller_id": "seller-a", "orders": 1369}]},
        "T2": {
            "sql": SQL,
            "scope": SCOPE,
            "rows": [{"seller_id": "seller-a", "category": "garden_tools", "orders": 1378}],
        },
    }
    with pytest.raises(ValueError, match="口径"):
        calculate_relation(evidence, "T2", ["rows", 0, "orders"], "T1", ["rows", 0, "orders"], "share")


def test_same_population_difference_keeps_source_paths():
    from data_contracts import calculate_relation

    evidence = {
        "T1": {
            "kind": "seller_group_profile",
            "scope": SCOPE,
            "rows": [{"seller_id": "seller-a", "orders": 1369}, {"seller_id": "seller-b", "orders": 1707}],
        }
    }
    result = calculate_relation(evidence, "T1", ["rows", 1, "orders"], "T1", ["rows", 0, "orders"], "difference")
    assert result["value"] == 338 and len(result["source_paths"]) == 2


def test_share_between_unrelated_sellers_is_not_a_composition():
    from data_contracts import calculate_relation

    evidence = {
        "T1": {
            "kind": "seller_group_profile",
            "scope": SCOPE,
            "rows": [{"seller_id": "seller-a", "orders": 1369}, {"seller_id": "seller-b", "orders": 1707}],
        }
    }
    with pytest.raises(ValueError, match="构成|包含"):
        calculate_relation(evidence, "T1", ["rows", 0, "orders"], "T1", ["rows", 1, "orders"], "share")


def test_coordinator_can_use_trusted_calculation_tool():
    from tool_catalog import coordinator_tools

    assert "calculate_evidence" in {tool["function"]["name"] for tool in coordinator_tools([])}


def test_explicit_period_difference_remains_allowed_with_windows_recorded():
    from data_contracts import calculate_relation

    evidence = {
        "T1": {"kind": "seller_group_profile", "scope": SCOPE, "rows": [{"seller_id": "seller-a", "orders": 1369}]},
        "T2": {
            "kind": "seller_group_profile",
            "scope": dict(SCOPE, end="2017-06-30"),
            "rows": [{"seller_id": "seller-a", "orders": 700}],
        },
    }
    result = calculate_relation(evidence, "T1", ["rows", 0, "orders"], "T2", ["rows", 0, "orders"], "difference")
    assert result["value"] == 669 and "query_scope" in result["comparability_notes"]


def test_actual_coordinator_records_calculation_as_new_host_evidence(tmp_path, monkeypatch):
    from contextlib import asynccontextmanager

    import unified_agent
    from test_evidence_trust import Decisions, invoke, tool
    from unified_agent import new_state

    @asynccontextmanager
    async def connection():
        yield object()

    async def tools(session):
        return [{"type": "function", "function": {"name": "analyze_data", "parameters": {"type": "object"}}}]

    async def call(session, name, args, scope):
        if name == "describe_data":
            return {"definitions": {}, "sql_tables": {}}
        return {"intent": "summary", "scope": scope, "rows": [{"orders": 10}, {"orders": 20}]}

    monkeypatch.setattr(unified_agent, "connect", connection)
    monkeypatch.setattr(unified_agent, "model_tools", tools)
    monkeypatch.setattr(unified_agent, "call", call)
    model = Decisions(
        [
            tool("analyze_data", {"kind": "summary"}),
            tool(
                "calculate_evidence",
                {
                    "left_source": "T1",
                    "left_path": ["rows", 1, "orders"],
                    "right_source": "T1",
                    "right_path": ["rows", 0, "orders"],
                    "operation": "difference",
                },
            ),
            {"content": "实际订单差值为10单。[T2]，商品覆盖可能有影响。"},
        ]
    )
    result, _ = invoke(tmp_path, new_state(SCOPE), model, "比较实际订单差值")
    assert result["evidence"]["T2"]["value"] == 10
    assert result["trace"][1]["transport"] == "host-calculation" and "可能" in result["answer"]


def test_count_distinct_constant_is_not_an_order_count():
    from data_contracts import describe_result

    result = describe_result(
        "readonly_sql", {}, {"sql": "SELECT COUNT(DISTINCT 1) AS orders FROM orders", "scope": SCOPE}, SCOPE
    )
    assert "orders" not in result["metrics"]


def test_many_to_many_amount_is_not_certified_as_item_grain():
    from data_contracts import describe_result

    result = describe_result(
        "readonly_sql",
        {},
        {"sql": "SELECT SUM(i.price) AS amount FROM items i JOIN payments p ON i.order_id=p.order_id", "scope": SCOPE},
        SCOPE,
    )
    assert "amount" not in result["metrics"]


def test_real_standard_data_envelope_uses_its_actual_intent():
    from data_contracts import describe_result

    result = describe_result(
        "analyze_data",
        {"group": "seller"},
        {
            "kind": "data",
            "intent": "ranking",
            "group_by": "seller",
            "scope": SCOPE,
            "rows": [{"group": "seller-a", "orders": 1369}],
        },
        SCOPE,
    )
    assert result["population"]["order_attribution"] == "single_seller"
    assert result["metrics"]["orders"]["unit"] == "orders"


def test_actual_local_mcp_standard_result_has_verified_contract():
    from mcp_bridge import call, connect

    async def query():
        async with connect() as session:
            return await call(session, "analyze_data", {"kind": "summary"}, SCOPE)

    result = asyncio.run(query())
    assert result["kind"] == "data" and result["intent"] == "summary"
    assert result["data_contract"]["semantics_verified"] is True
    assert result["data_contract"]["metrics"]["orders"]["unit"] == "orders"

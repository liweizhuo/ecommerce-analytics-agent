import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import pytest
from mcp_bridge import call, connect, model_tools
from period_analysis import compare_periods
from unified_agent import compact

SCOPE = {
    "start": "2016-09-04",
    "end": "2018-10-17",
    "state": "全部",
    "category": "fashion_male_clothing",
    "min_orders": 100,
}
DATES = {
    "current_start": "2018-04-01",
    "current_end": "2018-06-30",
    "reference_start": "2018-01-01",
    "reference_end": "2018-03-31",
}


def compare(**kw):
    return compare_periods(SCOPE, **dict(DATES, **kw))


def metric(r, key):
    return next(x for x in r["rows"] if x["metric"] == key)


def test_menswear_true_changes_and_denominators():
    r = compare()
    assert r["comparison_allowed"]
    orders = metric(r, "orders")
    assert orders["current"] == orders["reference"] == 8 and orders["delta"] == 0
    amount = metric(r, "delivered_item_value")
    assert amount["current"] == 772.79 and amount["reference"] == 938.69 and amount["delta"] == -165.9
    low = metric(r, "low_rate")
    assert (
        low["current_denominator"] == 7 and low["reference_denominator"] == 8 and low["percentage_point_change"] == -25
    )
    late = metric(r, "late_rate")
    assert late["reference"] == 0 and late["relative_change"] is None and late["change_status"] == "zero_reference"
    assert any(x["code"] == "sparse_orders" for x in r["period_check"]["issues"])


def test_furniture_does_not_invent_deterioration():
    r = compare_periods(dict(SCOPE, category="furniture_decor"), **DATES)
    row = metric(r, "late_rate")
    assert (row["current_numerator"], row["current_denominator"]) == (47, 1178)
    assert (row["reference_numerator"], row["reference_denominator"]) == (155, 1200)
    assert row["direction"] == "decrease"


def test_partial_quarter_respects_user_dates():
    r = compare(current_end="2018-05-31")
    assert r["comparison_allowed"]
    assert metric(r, "orders")["delta"] is not None
    assert any(x["code"] == "incomplete_calendar_period" for x in r["period_check"]["issues"])


def test_capture_collapse_even_inside_observed_range():
    r = compare(current_start="2018-07-01", current_end="2018-09-30")
    assert r["comparison_allowed"]
    assert any(
        x["code"] == "possible_capture_collapse" and x["period"] == "current" for x in r["period_check"]["issues"]
    )


def test_outside_history_does_not_return_fake_growth():
    r = compare(current_start="2026-10-01", current_end="2026-12-31")
    assert not r["comparison_allowed"] and metric(r, "low_rate")["current"] is None
    assert any(x["code"] == "outside_observed_dates" for x in r["period_check"]["issues"])


def test_overlapping_periods_allowed_with_notice():
    assert compare(reference_start="2018-04-01", reference_end="2018-06-30")["comparison_allowed"]


@pytest.mark.parametrize(
    "kw", [{"current_start": "oops"}, {"current_end": "2018-01-01"}, {"period_type": "week"}, {"seller_id": "fake"}]
)
def test_invalid_arguments(kw):
    with pytest.raises(ValueError):
        compare(**kw)


def test_custom_period_is_explicit_and_not_normalized_silently():
    r = compare(current_end="2018-05-31", period_type="custom")
    assert r["comparison_allowed"] and any(x["code"] == "custom_calendar" for x in r["period_check"]["issues"])


def test_full_metric_context_not_four_rows():
    from specialist_agents import _context_result

    r = compare()
    assert len(r["rows"]) > 4 and len(compact(r)["rows"]) == len(r["rows"]) and _context_result(r) == r
    assert [(x["metric"], x["current"], x["reference"]) for x in compact(r)["rows"]] == [
        (x["metric"], x["current"], x["reference"]) for x in r["rows"]
    ]


def test_ranking_threshold_does_not_remove_period_orders():
    r = compare_periods(dict(SCOPE, min_orders=500), **DATES)
    assert metric(r, "orders")["current"] == 8


def test_real_mcp_period_tools():
    async def check():
        async with connect() as session:
            names = {t["function"]["name"] for t in await model_tools(session)}
            assert {"check_periods", "compare_periods"} <= names
            r = await call(session, "compare_periods", DATES, SCOPE)
            assert metric(r, "orders")["current"] == 8
            guard = await call(session, "check_periods", dict(DATES, current_end="2018-05-31"), SCOPE)
            assert guard["comparison_allowed"]

    asyncio.run(check())


def test_decrease_magnitude_uses_signed_tool_delta():
    from unified_agent import verify_answer

    r = compare()
    verify_answer("金额下降165.90 BRL，相对下降17.67%。[T1]", {"T1": r})


def test_year_not_misclassified_as_quarter():
    r = compare(
        current_start="2018-01-01",
        current_end="2018-12-31",
        reference_start="2017-01-01",
        reference_end="2017-12-31",
        period_type="year",
    )
    assert r["comparison_allowed"]
    assert not any(x["code"] == "incomplete_calendar_period" for x in r["period_check"]["issues"])


def test_date_month_normalization_and_useful_fallback():
    from unified_agent import grounded_fallback, verify_answer

    r = compare(
        current_start="2018-01-01",
        current_end="2018-12-31",
        reference_start="2017-01-01",
        reference_end="2017-12-31",
        period_type="year",
    )
    verify_answer("2018年9月数据需核查。[T1]", {"T1": r})
    answer = grounded_fallback({"T1": r})
    assert "订单数" in answer and "查询结果已保留" not in answer


def test_blocked_period_answer_preserves_counts_and_rejects_growth_explanation():
    from unified_agent import blocked_period_answer

    r = compare(
        current_start="2018-01-01",
        current_end="2018-12-31",
        reference_start="2017-01-01",
        reference_end="2017-12-31",
        period_type="year",
    )
    assert blocked_period_answer({"T1": r}) is None
    assert blocked_period_answer({"T1": r, "T2": compare()}) is None


def test_user_defined_health_beauty_periods_continue_with_changes():
    r = compare_periods(
        dict(SCOPE, category="health_beauty"),
        current_start="2018-01-01",
        current_end="2018-10-17",
        reference_start="2017-01-01",
        reference_end="2017-12-31",
        period_type="custom",
    )
    assert r["comparison_allowed"]
    row = metric(r, "orders")
    assert row["current"] == 5350 and row["reference"] == 3370 and row["delta"] == 1980
    assert row["relative_change"] == pytest.approx(1980 / 3370)
    assert not any(x["severity"] == "block" for x in r["period_check"]["issues"])


def test_previous_dates_preserved_after_policy_change():
    from period_analysis import refresh_legacy_period_context

    old = {"kind": "period_check", "rows": [{"start": "2018-01-01", "end": "2018-10-17"}], "comparison_allowed": False}
    new = refresh_legacy_period_context(old)
    assert new["rows"] == old["rows"] and new["refresh_required"] and "refresh_required" not in old


def test_user_year_abbreviations_not_rejected_as_new_data():
    from unified_agent import verify_answer

    verify_answer("18年与17年比较。[T1]", {"T1": {"year": 2018}}, "为什么18年比17年多")


def test_requested_year_end_not_mislabeled_as_observed_coverage():
    r = compare(
        current_start="2018-01-01",
        current_end="2018-12-31",
        reference_start="2017-01-01",
        reference_end="2017-12-31",
        period_type="year",
    )
    p = r["period_check"]["rows"][0]
    assert p["end"] == "2018-12-31" and p["actual_end"] == "2018-10-17"
    assert p["coverage_calendar_days"] < p["calendar_days"] and r["comparison_allowed"]


def test_unobserved_period_has_no_fake_coverage_dates():
    r = compare(current_start="2026-01-01", current_end="2026-12-31", period_type="year")
    assert r["period_check"]["rows"][0]["actual_end"] is None

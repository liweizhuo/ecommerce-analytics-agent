import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
from evidence_view import business_view, format_value
from period_analysis import check_periods, compare_periods

S = {"start": "2016-09-04", "end": "2018-10-17", "state": "全部", "category": "health_beauty", "min_orders": 100}


def result():
    return compare_periods(S, "2018-01-01", "2018-12-31", "2017-01-01", "2017-12-31", period_type="year")


def test_business_comparison_dates_units_changes_and_denominators():
    v = business_view(result())
    table = v["table"]
    text = table.to_json(force_ascii=False)
    assert "2018-10-17" in text and "2018-12-31" not in text
    assert "用户指定" not in text and "calendar_days" not in text and "metric" not in table.columns
    assert "5,350" in text and "3,370" in text and "+58.75%" in text and "BRL" in text and "个百分点" in text
    assert any("低评分率：本期" in n and "/" in n for n in v["notes"])


def test_check_only_shows_business_counts():
    v = business_view(check_periods(S, "2018-01-01", "2018-12-31", "2017-01-01", "2017-12-31", period_type="year"))
    assert set(v["table"].columns) == {"统计期间", "订单数", "已送达订单", "有效评价订单", "可判断延迟订单"}


def test_no_observation_is_not_zero_in_business_comparison():
    r = compare_periods(S, "2026-01-01", "2026-12-31", "2017-01-01", "2017-12-31", period_type="year")
    v = business_view(r)
    col = next(c for c in v["table"] if c.startswith("本期"))
    assert set(v["table"][col]) == {"—"} and all(x["current"] is None for x in r["rows"])


def test_old_cache_dates_capped_without_requested_fields():
    r = result()
    for p in r["period_check"]["rows"]:
        p.pop("actual_start")
        p.pop("actual_end")
    text = business_view(r)["table"].to_json(force_ascii=False)
    assert "2018-10-17" in text and "2018-12-31" not in text


def test_comment_samples_show_text_not_internal_ids():
    v = business_view(
        {
            "sample_count": 1,
            "matched_orders": 27,
            "rows": [{"ref": "E1", "score": 1, "text": "Nao recebi", "order_id": "hidden"}],
        }
    )
    assert v["table"].empty and v["comments"][0]["text"] == "Nao recebi" and "27" in v["notes"][0]


def test_generic_internal_fields_removed_and_true_zero_preserved():
    v = business_view(
        {"rows": [{"orders": 0, "calendar_days": 365, "comparison_allowed": True, "actual_end": "2018-12-31"}]}
    )
    assert list(v["table"].columns) == ["订单数"] and v["table"].iloc[0, 0] == 0
    assert format_value(None, "ratio") == "—" and format_value(0, "ratio") == "0.00%"

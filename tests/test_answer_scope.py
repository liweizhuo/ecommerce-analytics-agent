import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
from answer_scope import scope_intro, with_scope


def evidence(kind="period_comparison", metric="orders"):
    check = {
        "scope_filters": {"category": "health_beauty", "state": "全部"},
        "observed_dates": {"start": "2016-09-04", "end": "2018-10-17"},
        "rows": [
            {
                "period": "current",
                "start": "2018-01-01",
                "end": "2018-12-31",
                "actual_start": "2018-01-01",
                "actual_end": "2018-10-17",
            },
            {
                "period": "reference",
                "start": "2017-01-01",
                "end": "2017-12-31",
                "actual_start": "2017-01-01",
                "actual_end": "2017-12-31",
            },
        ],
    }
    return {"T1": {"kind": kind, "metric": metric, "period_check": check}}


def test_overview_scope_dates_and_mixed_status_metrics():
    text = scope_intro(evidence())
    assert "健康美容" in text and "2018-10-17" in text and "2018-12-31" not in text
    assert "订单数含全部状态" in text and "买家仅计已送达" in text and "不含运费" in text


def test_order_factors_do_not_claim_delivered_or_new_customers():
    text = scope_intro(evidence("change_contributions"))
    assert "观察买家均按全部订单状态" in text and "不是实际新增订单条数" in text and "仅计已送达" not in text


def test_amount_factors_use_delivered_item_amount():
    text = scope_intro(evidence("change_contributions", "delivered_item_value"))
    assert "已送达订单的商品明细" in text and "BRL" in text and "全部订单状态" not in text


def test_cached_or_historical_answers_get_scope_once():
    e = evidence()
    text = with_scope("增加1,980单。[T1]", e)
    assert with_scope(text, e) == text and "增加1,980单。[T1]" in text


def test_no_business_evidence_does_not_invent_scope():
    assert with_scope("请明确问题", {}) == "请明确问题"

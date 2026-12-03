import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import numpy as np
import pandas as pd
import pytest
from analytics import (
    category_sales,
    diagnostics,
    grouped,
    load_data,
    payment_stats,
    repeat_customers,
    select_orders,
    seller_sales,
    subset_rows,
    summary,
)


@pytest.fixture(scope="module")
def data():
    return load_data()


def test_order_grain(data):
    o, _, _ = data
    assert len(o) == 99441 and o.order_id.is_unique
    assert o.review_id.notna().sum() == 98673


def test_order_money_and_item_sales(data):
    o, i, p = data
    a = category_sales(i, o)
    assert np.isclose(a["商品金额"].sum(), o.loc[o.order_status.eq("delivered"), "item_value"].sum())
    b = seller_sales(i, o)
    assert np.isclose(b["商品金额"].sum(), a["商品金额"].sum())


def test_filters_propagate(data):
    o, i, p = data
    part = select_orders(o, "2018-01-01", "2018-03-31", "SP", "health_beauty")
    assert len(part) > 0 and part.customer_state.eq("SP").all()
    assert part.category_count.eq(1).all() and part.single_category.eq("health_beauty").all()
    assert part.purchased_at.ge(pd.Timestamp("2018-01-01")).all()
    assert part.purchased_at.lt(pd.Timestamp("2018-04-01")).all()
    assert set(subset_rows(i, part).order_id) <= set(part.order_id)
    assert set(subset_rows(p, part).order_id) <= set(part.order_id)


def test_payment_no_item_fanout(data):
    o, i, p = data
    a = payment_stats(p, o)
    assert np.isclose(a["支付金额"].sum(), p.payment_value.sum())
    assert np.isclose(a["金额占比"].sum(), 1)


def test_denominators(data):
    o, _, _ = data
    s = summary(o)
    assert s["low_rate"] == s["low_orders"] / s["rated_orders"]
    assert s["late_rate"] == s["late_orders"] / s["late_eligible"]
    g = grouped(o, "customer_state")
    assert g.orders.sum() == len(o)
    assert g.low_orders.sum() == s["low_orders"]
    assert g.rated_orders.sum() == s["rated_orders"]


def test_empty_and_small_groups(data):
    o, i, p = data
    e = o.iloc[0:0]
    assert summary(e)["orders"] == 0 and np.isnan(summary(e)["low_rate"])
    assert grouped(e, "customer_state").empty
    assert "late_eligible" in grouped(e, "customer_state").columns
    assert category_sales(i, e).empty and payment_stats(p, e).empty
    assert len(diagnostics(e)) == 4


def test_repeat_window_and_maturity(data):
    template = data[0].iloc[[0] * 7].copy().reset_index(drop=True)
    template["customer_unique_id"] = ["a", "a", "b", "b", "c", "c", "d"]
    template["order_id"] = [str(x) for x in range(7)]
    template["order_status"] = "delivered"
    template["purchased_at"] = pd.to_datetime(
        ["2018-01-01", "2018-01-10", "2018-01-01", "2018-02-10", "2018-02-20", "2018-02-21", "2018-01-01"]
    )
    s, c = repeat_customers(template, "2018-02-28")
    assert s["buyers"] == 4 and s["repeat_buyers"] == 3
    assert s["mature_buyers"] == 3 and s["repeat_30"] == 1
    assert s["repeat_30_rate"] == pytest.approx(1 / 3)


def test_diagnostics_domains(data):
    d = diagnostics(data[0], 100)
    assert {"订单状态", "客户反馈", "履约", "品类", "商家", "地区"} <= set(d["分析方向"])
    assert (d["涉及订单"] <= d["分母订单"]).all()

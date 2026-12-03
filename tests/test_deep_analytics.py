import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import numpy as np
import pytest
from analytics import MODULES, load_data, select_orders
from deep_analytics import (
    cohort_activity,
    complete_month_changes,
    customer_frame,
    deep_sections,
    repeat_horizons,
    wilson,
)


@pytest.fixture(scope="module")
def data():
    return load_data()


def test_wilson_edges():
    lo, hi = wilson([0, 10, 0], [10, 10, 0])
    assert lo[0] == pytest.approx(0) and hi[1] == pytest.approx(1)
    assert hi[0] == pytest.approx(0.27754, abs=0.0001)
    assert np.isnan(lo[2]) and np.isnan(hi[2])


def test_comparable_months(data):
    o, _, _ = data
    o = select_orders(o, "2018-01-01", "2018-03-15")
    changes = complete_month_changes(o, "2018-01-01", "2018-03-15", 100).set_index("月份")
    assert not changes.loc["2018-01", "可比月份"]
    assert changes.loc["2018-02", "可比月份"]
    assert not changes.loc["2018-03", "可比月份"]
    assert np.isnan(changes.loc["2018-03", "订单环比"])
    assert changes.loc["2018-02", "订单环比"] == pytest.approx(
        changes.loc["2018-02", "订单数"] / changes.loc["2018-01", "订单数"] - 1
    )


def test_status_proportions(data):
    o, i, p = data
    parts = deep_sections("订单状态分析", o, i, p, o.purchased_at.min().date(), o.purchased_at.max().date())
    x = parts[1]["table"]
    assert np.allclose(x.groupby("月份")["状态占比"].sum(), 1)


def test_customer_horizons_and_cohorts(data):
    o, i, p = data
    end = o.purchased_at.max().date()
    r = repeat_horizons(o, end)
    assert (r["成熟买家"].diff().dropna() <= 0).all()
    assert (r["复购买家"] <= r["成熟买家"]).all()
    c = cohort_activity(o, end)
    z = c[c["购买月龄"].eq("M0")]["购买活跃比例"].dropna()
    assert np.allclose(z, 1)
    assert (c["购买活跃比例"].dropna().between(0, 1)).all()


def test_rfm_ties_do_not_invent_frequency(data):
    c = customer_frame(data[0], data[0].purchased_at.max().date())
    assert c.groupby("订单数")["F分"].nunique().max() == 1
    assert len(c) == data[0].loc[data[0].order_status.eq("delivered"), "customer_unique_id"].nunique()
    assert c["商品金额"].sum() == pytest.approx(data[0].loc[data[0].order_status.eq("delivered"), "item_value"].sum())


def test_payment_order_classification(data):
    o, i, p = data
    parts = deep_sections("支付与运费分析", o, i, p, o.purchased_at.min().date(), o.purchased_at.max().date())
    assert parts[0]["table"]["订单数"].sum() == len(o)
    assert parts[2]["table"]["支付记录金额"].sum() == pytest.approx(p.payment_value.sum())


def test_problem_overlap_and_coverage(data):
    o, i, p = data
    parts = deep_sections("综合诊断", o, i, p, o.purchased_at.min().date(), o.purchased_at.max().date())
    matrix = parts[0]["table"].pivot(index="信号A", columns="信号B", values="共同订单")
    assert np.array_equal(matrix.values, matrix.values.T)
    assert matrix.loc["低评分", "低评分"] == o.low_score.fillna(False).sum()
    assert matrix.loc["取消", "延迟送达"] == 0
    assert (parts[3]["table"]["可用订单"] <= len(o)).all()


def test_all_modules_empty(data):
    o, i, p = data
    e = o.iloc[:0]
    for module in MODULES:
        parts = deep_sections(module, e, i, p, "2018-01-01", "2018-01-31", 100)
        assert len(parts) == 4, module


def test_category_combo_and_money(data):
    o, i, p = data
    parts = deep_sections("商品与品类分析", o, i, p, o.purchased_at.min().date(), o.purchased_at.max().date())
    assert parts[0]["table"]["商品金额"].sum() == pytest.approx(
        o.loc[o.order_status.eq("delivered"), "item_value"].sum()
    )
    assert parts[0]["table"]["累计金额占比"].iloc[-1] == pytest.approx(1)
    pairs = parts[3]["table"]
    assert (pairs["共同出现订单"] <= len(o)).all()

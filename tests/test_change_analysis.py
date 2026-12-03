import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import pytest
from change_analysis import _group, change_contributions
from data_tools import source
from evidence_view import business_view
from mcp_bridge import call, connect

S = {"start": "2016-09-04", "end": "2018-10-17", "state": "全部", "category": "health_beauty", "min_orders": 100}
D = {
    "current_start": "2018-01-01",
    "current_end": "2018-10-17",
    "reference_start": "2017-01-01",
    "reference_end": "2017-12-31",
}


@pytest.mark.parametrize("dimension", ["product", "seller", "state", "city", "customer_type"])
@pytest.mark.parametrize("metric", ["orders", "delivered_item_value"])
def test_all_dimensions_reconcile_and_factors(dimension, metric):
    r = change_contributions(S, **D, dimension=dimension, metric=metric, limit=3)
    assert r["reconciliation"]["passed"] and r["available"]
    assert sum(x["delta"] for x in r["rows"]) == pytest.approx(r["reconciliation"]["delta"], abs=0.00001)
    assert r["factors"]["contribution_sum"] == pytest.approx(r["reconciliation"]["delta"], abs=0.00001)
    if metric == "orders":
        assert r["reconciliation"] == {
            "current": 5350,
            "reference": 3370,
            "delta": 1980,
            "displayed_delta_sum": 1980,
            "passed": True,
        }
    else:
        assert r["reconciliation"]["delta"] == pytest.approx(277938.69)
    assert len(r["rows"]) <= 7
    v = business_view(r)
    assert v["table"].iloc[-1, 0] == "总体合计" and "scope" not in str(v["table"].columns)


def test_multi_product_and_multi_seller_not_double_counted():
    full, items, _ = source()
    o = full[full.category_count.eq(1) & full.single_category.eq("health_beauty")].head(200)
    for dim in ["product", "seller"]:
        grouped = _group(o, items, dim, "orders", full.groupby("customer_unique_id").purchased_at.min(), "2016-09-04")
        assert sum(grouped.values()) == len(o)


def test_customer_buckets_are_observed_not_lifecycle_new():
    r = change_contributions(S, **D, dimension="customer_type")
    assert "首次观察" in str(r["rows"]) and "生命周期" in r["note"]
    assert "新客户" not in str(r["rows"])


@pytest.mark.parametrize("kw", [{"dimension": "age"}, {"metric": "profit"}, {"limit": 0}, {"limit": True}])
def test_invalid(kw):
    with pytest.raises(ValueError):
        change_contributions(S, **D, **kw)


def test_no_historical_data_not_zero_contribution():
    r = change_contributions(S, **dict(D, current_start="2026-01-01", current_end="2026-12-31"))
    assert not r["available"] and r["rows"] == []


def test_real_mcp_contributions():
    async def run():
        async with connect() as session:
            return await call(session, "change_contributions", dict(D, dimension="state"), S)

    assert asyncio.run(run())["reconciliation"]["delta"] == 1980

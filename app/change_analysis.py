"""Additive period contributions and accounting decompositions, not causal estimates."""

import itertools
import math

import pandas as pd
from analysis_tools import clean
from data_tools import source
from period_analysis import _context

DIMENSIONS = {"product", "seller", "state", "city", "customer_type"}


def _order_keys(o, items, dimension, first, start):
    if dimension == "state":
        return o.customer_state.fillna("未知地区")
    if dimension == "city":
        return o.customer_state.fillna("未知州") + " / " + o.customer_city.fillna("未知城市")
    if dimension == "customer_type":
        dates = o.customer_unique_id.map(first)
        return dates.map(
            lambda x: (
                "首次观察买家"
                if pd.notna(x) and x >= pd.Timestamp(start)
                else "此前已观察买家"
                if pd.notna(x)
                else "未知买家"
            )
        )
    if dimension == "seller":
        return (
            o.single_seller_id.where(o.seller_count.eq(1), "多商家订单")
            .where(o.seller_count.ge(1), "无商家明细")
            .fillna("未知商家")
        )
    selected = items[items.order_id.isin(o.order_id)]
    mapping = selected.groupby("order_id").product_id.agg(["nunique", "first"])
    keys = o.order_id.map(mapping["first"])
    counts = o.order_id.map(mapping["nunique"])
    return keys.where(counts.eq(1), "多商品订单").where(counts.ge(1), "无商品明细").fillna("未知商品")


def _group(o, items, dimension, metric, first, start):
    if metric == "orders":
        keys = _order_keys(o, items, dimension, first, start)
        return pd.DataFrame({"group": keys, "value": 1}).groupby("group", dropna=False).value.sum().to_dict()
    delivered = o[o.order_status.eq("delivered")]
    x = items[items.order_id.isin(delivered.order_id)].copy()
    if x.price.isna().any() or delivered.item_value.isna().any():
        raise ValueError("商品金额缺失，不能将缺失金额当成零进行贡献对账。")
    if x.empty:
        return {}
    if dimension in ["product", "seller"]:
        x["group"] = x["product_id" if dimension == "product" else "seller_id"].fillna("未知对象")
    else:
        mapping = pd.Series(_order_keys(delivered, items, dimension, first, start).values, index=delivered.order_id)
        x["group"] = x.order_id.map(mapping).fillna("未知对象")
    x["cents"] = (x.price * 100).round().astype("int64")
    return {k: int(v) / 100 for k, v in x.groupby("group").cents.sum().items()}


def _factors(frames, items, metric):
    values = []
    for o in frames:
        if metric == "orders":
            b = int(o.customer_unique_id.nunique())
            values.append([b, len(o) / b if b else None])
        else:
            d = o[o.order_status.eq("delivered")]
            x = items[items.order_id.isin(d.order_id)]
            amount = round(float(d.item_value.sum()), 2)
            values.append([len(d), len(x) / len(d) if len(d) else None, amount / len(x) if len(x) else None])
    labels = (
        ["观察买家数", "每位买家订单数"]
        if metric == "orders"
        else ["已送达订单数", "每单商品明细项数", "每项平均商品金额"]
    )
    if any(v is None for row in values for v in row):
        return {"available": False, "rows": [], "note": "有一期间无有效分母，不强行计算因素贡献。"}
    old, new = values[1], values[0]
    contrib = [0.0] * len(old)
    orders = list(itertools.permutations(range(len(old))))
    for order in orders:
        work = old.copy()
        for j in order:
            previous = math.prod(work)
            work[j] = new[j]
            contrib[j] += math.prod(work) - previous
    contrib = [x / len(orders) for x in contrib]
    return {
        "available": True,
        "method": "symmetric_accounting" if len(old) == 2 else "shapley_accounting",
        "rows": [
            {"factor": labels[i], "current": new[i], "reference": old[i], "contribution": contrib[i]}
            for i in range(len(old))
        ],
        "contribution_sum": sum(contrib),
        "note": "恒等式变化分解，不是因果影响；不同维度和因素分解不能彼此相加。",
    }


def change_contributions(
    scope,
    current_start,
    current_end,
    reference_start,
    reference_end,
    dimension="state",
    metric="orders",
    limit=5,
    seller_id="",
    period_type="custom",
):
    """按维度分配两期总量差异并校验贡献合计；这是核算拆分，不是因果归因。"""
    if dimension not in DIMENSIONS:
        raise ValueError("dimension必须为product/seller/state/city/customer_type。")
    if metric not in ["orders", "delivered_item_value"]:
        raise ValueError("metric只支持orders或delivered_item_value。")
    if type(limit) is not int or not 1 <= limit <= 20:
        raise ValueError("limit必须为1至20的整数。")
    check, frames, items = _context(
        scope, current_start, current_end, reference_start, reference_end, seller_id, period_type
    )
    if not check["comparison_allowed"]:
        return clean(
            {
                "kind": "change_contributions",
                "available": False,
                "period_check": check,
                "dimension": dimension,
                "metric": metric,
                "rows": [],
                "note": "期间完全没有对应历史数据，无法做增减贡献对账。",
            }
        )
    first = source()[0].groupby("customer_unique_id").purchased_at.min()
    current = _group(frames[0], items, dimension, metric, first, current_start)
    reference = _group(frames[1], items, dimension, metric, first, reference_start)
    rows = []
    for key in sorted(set(current) | set(reference)):
        a = current.get(key, 0)
        b = reference.get(key, 0)
        delta = a - b
        if metric != "orders":
            delta = round(delta, 2)
        state = (
            "两期都有"
            if key in current and key in reference
            else "仅本期有记录"
            if key in current
            else "仅对比期有记录"
        )
        rows.append({"group": str(key), "current": a, "reference": b, "delta": delta, "group_state": state})
    positive = sorted([r for r in rows if r["delta"] > 0], key=lambda r: (-r["delta"], r["group"]))[:limit]
    negative = sorted([r for r in rows if r["delta"] < 0], key=lambda r: (r["delta"], r["group"]))[:limit]
    shown = positive + negative
    shownkeys = {r["group"] for r in shown}
    other = [r for r in rows if r["group"] not in shownkeys]
    if other:
        shown.append(
            {
                "group": "其余对象（合计）",
                "current": sum(r["current"] for r in other),
                "reference": sum(r["reference"] for r in other),
                "delta": sum(r["delta"] for r in other),
                "group_state": "合计" + str(len(other)) + "组",
            }
        )
    expected = []
    for o in frames:
        expected.append(
            len(o) if metric == "orders" else round(float(o.loc[o.order_status.eq("delivered"), "item_value"].sum()), 2)
        )
    totals = [sum(current.values()), sum(reference.values())]
    delta = expected[0] - expected[1]
    if metric != "orders":
        delta = round(delta, 2)
    reconciled = all(
        math.isclose(t, e, abs_tol=0.000001, rel_tol=0) for t, e in zip(totals, expected)
    ) and math.isclose(sum(r["delta"] for r in shown), delta, abs_tol=0.000001, rel_tol=0)
    if not reconciled:
        raise ValueError("贡献合计未与总体变化对齐，停止交付。")
    factors = _factors(frames, items, metric)
    if factors["available"] and not math.isclose(factors["contribution_sum"], delta, abs_tol=0.000001, rel_tol=0):
        raise ValueError("因素分解未与总体变化对齐。")
    notes = [
        "分别展示增量和减量最大的对象，其余对象合并保留，合计等于总体变化。",
        "贡献表示增量构成，不证明这些对象造成增长；各维度都是同一总体的不同拆法，不能跨维度相加。",
    ]
    if dimension == "product" and metric == "orders":
        notes.append("单一商品ID订单归入该商品；多商品订单单独成组，避免一单重复贡献。")
    if dimension == "seller" and metric == "orders":
        notes.append("多商家订单单独成组；不把同一订单完整分摊给多个商家。")
    if dimension in ["product", "seller"] and metric != "orders":
        notes.append("商品金额按实际明细归属；仅本期有成交不表示新品上架或新商家入驻。")
    if dimension == "customer_type":
        notes.append("按平台数据内首次观察购买时间划分，不是生命周期新老客；历史起点之前未知。")
    return clean(
        {
            "kind": "change_contributions",
            "available": True,
            "period_check": check,
            "dimension": dimension,
            "metric": metric,
            "unit": "count" if metric == "orders" else "BRL",
            "rows": shown,
            "group_count": len(rows),
            "omitted_groups": len(other),
            "reconciliation": {
                "current": expected[0],
                "reference": expected[1],
                "delta": delta,
                "displayed_delta_sum": sum(r["delta"] for r in shown),
                "passed": reconciled,
            },
            "factors": factors,
            "note": " ".join(notes),
        }
    )

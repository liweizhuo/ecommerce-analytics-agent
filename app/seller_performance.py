"""Single-seller observed performance and explicit dominant-category peers."""

import pandas as pd
from analysis_tools import clean
from analytics import category_name
from change_analysis import _order_keys
from data_tools import frames

RULE = "单商家订单，含全部订单状态，按下单日期归属"


def base(scope, seller_id):
    if not seller_id:
        raise ValueError("商家表现调查必须绑定明确商家。")
    s, o, i, _ = frames(scope, seller_id)
    if o.empty:
        raise ValueError("该商家在当前范围没有订单。")
    return s, o, i


def grouped(keys, total, limit=5):
    values = keys.fillna("未知").value_counts()
    rows = [{"group": str(k), "orders": int(v), "share": int(v) / total} for k, v in values.items()]
    shown = rows[:limit]
    if len(rows) > limit:
        shown.append(
            {
                "group": "其余对象（合计）",
                "orders": sum(x["orders"] for x in rows[limit:]),
                "share": sum(x["orders"] for x in rows[limit:]) / total,
            }
        )
    return {
        "rows": shown,
        "group_count": len(rows),
        "sum": sum(x["orders"] for x in shown),
        "passed": sum(x["orders"] for x in shown) == total,
    }


def seller_profile(scope, seller_id):
    """单商家描述性画像；观察期成交记录不代表开店时间，首次观察买家不代表生命周期新客。"""
    s, o, i = base(scope, seller_id)
    n = len(o)
    buyers = o.groupby("customer_unique_id").size()
    months = o.purchased_at.dt.strftime("%Y-%m").value_counts().sort_index()
    categories = o.single_category.where(o.category_count.eq(1), "多品类订单").fillna("未知品类")
    products = _order_keys(o, i, "product", pd.Series(dtype="datetime64[ns]"), s["start"])
    summary = {
        "orders": n,
        "buyers": len(buyers),
        "orders_per_buyer": n / len(buyers) if len(buyers) else None,
        "repeat_buyers": int((buyers > 1).sum()),
        "observed_first_order": str(o.purchased_at.min().date()),
        "observed_last_order": str(o.purchased_at.max().date()),
        "observed_days": int((o.purchased_at.max().normalize() - o.purchased_at.min().normalize()).days) + 1,
        "observed_months": len(months),
    }
    return clean(
        {
            "kind": "seller_profile",
            "available": True,
            "seller_id": seller_id,
            "scope": s,
            "metric": "orders",
            "accounting": RULE,
            "summary": summary,
            "categories": grouped(categories, n),
            "products": grouped(products, n),
            "monthly": [{"month": str(k), "orders": int(v)} for k, v in months.items()],
            "rows": [summary],
            "note": "首次与末次成交仅为本地观察记录，不是开店时间；买家为观察买家。多商品/多品类订单单独成组，不重复累计。",
        }
    )


def seller_peers(scope, seller_id, comparison_seller_id=""):
    """按主营品类或用户指定商家构造描述性对照；匹配不等于已控制价格、商品和经营时长。"""
    s, target, _ = base(scope, seller_id)
    _, all_orders, _, _ = frames(scope)
    single = all_orders[all_orders.seller_count.eq(1)].copy()
    category = single[single.category_count.eq(1) & single.single_category.notna()]
    counts = (
        category.groupby(["single_seller_id", "single_category"])
        .size()
        .rename("orders")
        .reset_index()
        .sort_values(["single_seller_id", "orders", "single_category"], ascending=[True, False, True])
    )
    dominant = counts.drop_duplicates("single_seller_id").set_index("single_seller_id").single_category
    if seller_id not in dominant.index and not comparison_seller_id:
        return clean(
            {
                "kind": "seller_peers",
                "available": False,
                "seller_id": seller_id,
                "scope": s,
                "metric": "orders",
                "accounting": RULE,
                "rows": [],
                "message": "目标缺少单品类订单，无法形成主营品类对照。",
            }
        )
    cat = dominant.get(seller_id, "未知品类")
    ids = dominant[dominant.eq(cat)].index
    if comparison_seller_id:
        if comparison_seller_id == seller_id:
            raise ValueError("指定对照不能与目标相同。")
        base(s, comparison_seller_id)
        ids = [seller_id, comparison_seller_id]
    cohort = single[single.single_seller_id.isin(ids)]
    records = []
    for sid, g in cohort.groupby("single_seller_id"):
        if len(g) < s["min_orders"] and sid != seller_id and not comparison_seller_id:
            continue
        buyers = g.customer_unique_id.nunique()
        records.append(
            {
                "seller_id": sid,
                "orders": len(g),
                "buyers": int(buyers),
                "orders_per_buyer": len(g) / buyers if buyers else None,
                "observed_months": g.purchased_at.dt.to_period("M").nunique(),
                "observed_first_order": str(g.purchased_at.min().date()),
                "observed_last_order": str(g.purchased_at.max().date()),
            }
        )
    records.sort(key=lambda x: (-x["orders"], x["seller_id"]))
    others = [x for x in records if x["seller_id"] != seller_id]
    own = next(x for x in records if x["seller_id"] == seller_id)
    median = float(pd.Series([x["orders"] for x in others]).median()) if others else None
    return clean(
        {
            "kind": "seller_peers",
            "available": True,
            "seller_id": seller_id,
            "scope": s,
            "metric": "orders",
            "accounting": RULE,
            "cohort_category": cat,
            "comparison_seller_id": comparison_seller_id,
            "cohort_label": "用户指定对照" if comparison_seller_id else category_name(cat),
            "cohort_definition": "用户指定的两个商家，使用相同筛选范围与订单口径，不套用排名样本门槛。"
            if comparison_seller_id
            else "同期、同地区筛选下，主营品类相同的商家；主营品类按单品类订单量最多确定，平局按品类编码排序。订单量计同范围全部单商家订单。对照商家达到样本门槛，目标商家不受门槛过滤。",
            "peer_count": len(others),
            "target_rank": next(j + 1 for j, x in enumerate(records) if x["seller_id"] == seller_id),
            "peer_median_orders": median,
            "target_vs_peer_median": len(target) - median if median is not None else None,
            "rows": [own] + others[:5],
            "note": "主营品类匹配不等于商品、价格、观察时长都相同；只提供描述性对照，不证明因果。",
        }
    )


def render_performance(evidence, status="completed"):
    profiles = [(eid, d) for eid, d in evidence.items() if d.get("kind") == "seller_profile" and d.get("available")]
    if not profiles:
        return "尚未取得该商家的表现数据，调查未完成。"
    eid, p = profiles[-1]
    x = p["summary"]
    s = p["scope"]
    lines = [
        f"按 {s['start']} 至 {s['end']} 当前筛选范围，商家 {p['seller_id']} 共 {x['orders']:,} 单（单商家订单、含全部状态）。",
        "",
        "**订单由哪些部分构成**",
    ]
    for row in p["categories"]["rows"][:3]:
        lines.append(f"- {category_name(row['group'])}：{row['orders']:,} 单，占 {row['share']:.2%}。")
    lines.extend(
        [
            f"- 观察买家 {x['buyers']:,} 人，每位买家 {x['orders_per_buyer']:.2f} 单，其中 {x['repeat_buyers']:,} 人在当前范围下单超过一次。",
            f"- 首末成交记录为 {x['observed_first_order']} 至 {x['observed_last_order']}，有成交记录的月份共 {x['observed_months']} 个；不等同于真实开店时长。",
            "[" + eid + "]",
        ]
    )
    for ref, d in evidence.items():
        if d.get("kind") != "seller_peers" or not d.get("available"):
            continue
        lines.extend(
            [
                "",
                "**和谁相比**",
                f"按相同筛选范围，{'使用用户指定的商家对照' if d.get('comparison_seller_id') else '按相同主营品类（' + d['cohort_label'] + '）选出对照商家'}，共 {d['peer_count']} 家。",
            ]
        )
        if d["peer_count"]:
            lines.append(
                f"目标订单量在含自身的对照组中排第 {d['target_rank']}，其他商家订单数中位数为 {d['peer_median_orders']:,.1f} 单。"
            )
        else:
            lines.append("当前没有符合门槛的其他商家，不能形成有效的同类对照。")
        lines.extend([d["cohort_definition"], "[" + ref + "]"])
    lines.extend(
        [
            "",
            "**可以解释到哪一步**",
            "以上说明订单构成、买家购买情况和同类相对位置。要确认领先的业务动因，还需进一步控制商品结构、价格和观察时长等差异；不能据此断言广告投放或流量带来了领先。",
        ]
    )
    if status != "completed":
        lines.extend(["", "调查尚未完成，以上仅列已取得的事实。"])
    return "\n".join(lines)


def seller_group_profile(scope, seller_ids, seller_id=""):
    """批量比较指定商家。订单与商品明细分别聚合，避免 JOIN 将订单数或金额重复放大。"""
    import re

    if (
        not isinstance(seller_ids, list)
        or not seller_ids
        or any(not isinstance(s, str) or not re.fullmatch(r"[0-9a-f]{32}", s) for s in seller_ids)
    ):
        raise ValueError("需提供真实商家ID列表。")
    ids = list(dict.fromkeys(seller_ids))
    if seller_id and ids != [seller_id]:
        raise ValueError("已绑定单商家时不能替换成其他商家。")
    s, o, i, _ = frames(scope)
    o = o[o.seller_count.eq(1)].copy()
    items = i[i.order_id.isin(o.order_id)]
    products = items.groupby("seller_id").product_id.nunique()
    categories = items.groupby("seller_id").category.nunique()
    records = []
    for sid, g in o.groupby("single_seller_id"):
        buyers = g.groupby("customer_unique_id").size()
        months = g.purchased_at.dt.to_period("M").nunique()
        records.append(
            {
                "seller_id": sid,
                "orders": len(g),
                "buyers": len(buyers),
                "repeat_buyers": int((buyers > 1).sum()),
                "orders_per_buyer": len(g) / len(buyers) if len(buyers) else None,
                "observed_months": int(months),
                "orders_per_active_month": len(g) / months if months else None,
                "products": int(products.get(sid, 0)),
                "categories": int(categories.get(sid, 0)),
            }
        )
    by_id = {x["seller_id"]: x for x in records}
    rows = [by_id[sid] for sid in ids if sid in by_id]
    peers = [x for x in records if x["seller_id"] not in ids and x["orders"] >= s["min_orders"]]
    metrics = [
        "orders",
        "buyers",
        "repeat_buyers",
        "orders_per_buyer",
        "observed_months",
        "orders_per_active_month",
        "products",
        "categories",
    ]
    comparison = {
        "merchant_count": len(peers),
        "definition": "同筛选范围、单商家订单、订单数达到样本门槛的其余商家；未匹配主营品类、商品价格或观察时长，仅为描述性基准。",
        "medians": {key: float(pd.Series([x[key] for x in peers]).median()) if peers else None for key in metrics},
    }
    return clean(
        {
            "kind": "seller_group_profile",
            "scope": s,
            "seller_ids": ids,
            "available": bool(rows),
            "rows": rows,
            "seller_count": len(rows),
            "selected_medians": {
                key: float(pd.Series([row[key] for row in rows]).median()) if rows else None for key in metrics
            },
            "comparison": comparison,
            "missing_sellers": [sid for sid in ids if sid not in by_id],
            "accounting": RULE,
            "note": "订单与买家从订单事实表计算；商品和品类另行去重，避免明细关联放大订单。商品数是有成交SKU，不是在售数；月份是有成交月份，不是开店时长；各商家买家数不能相加当独立买家总数。差异是解释线索，不是流量或营销因果证明。",
        }
    )


def render_group_performance(data, reference="T1"):
    """模型不可用时展示可复算的群体事实；比较中位数，不把各商家买家数相加当去重总人数。"""
    rows = data.get("rows", [])
    if not rows:
        return "这些商家在当前范围没有可用订单记录。[" + reference + "]"
    peer = data.get("comparison", {})
    medians = peer.get("medians", {})
    selected = data.get("selected_medians", {})
    scope = data["scope"]
    lines = [
        "继续分析上轮这 "
        + str(len(rows))
        + " 家商家。按 "
        + scope["start"]
        + " 至 "
        + scope["end"]
        + " 的单商家订单统计，现有数据可从以下几方面解释规模差异：",
        "",
    ]
    labels = {
        "buyers": "观察买家覆盖",
        "orders_per_buyer": "每位买家订单数",
        "observed_months": "有成交月份数",
        "products": "有成交商品数",
    }
    for key, label in labels.items():
        own = selected.get(key)
        if own is None:
            continue
        baseline = medians.get(key)

        def value(x):
            precision = 4 if key == "orders_per_buyer" else 2
            return format(x, f",.{precision}f").rstrip("0").rstrip(".")

        text = "- **" + label + "**：这组商家的中位数为 " + value(own)
        if baseline is not None:
            text += (
                "，其余达到门槛商家的中位数为 "
                + value(baseline)
                + "，前者"
                + ("按显示精度接近" if value(own) == value(baseline) else "高于" if own > baseline else "低于")
                + "后者"
            )
        lines.append(text + "。")
    lines += [
        "",
        "订单规模可拆为观察买家数与每位买家订单数。上述结果区分买家覆盖、购买频次、成交月份和商品覆盖的差异，不能把订单多直接归因于营销或物流。",
        "",
        "| 商家 | 订单数 | 观察买家数 | 有成交月份 |",
        "| --- | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            "| "
            + row["seller_id"]
            + " | "
            + format(row["orders"], ",")
            + " | "
            + format(row["buyers"], ",")
            + " | "
            + str(row["observed_months"])
            + " |"
        )
    lines += ["", peer.get("definition", "") + " 有成交月份不等于开店时长，成交SKU不等于在售数。[" + reference + "]"]
    return "\n".join(lines)

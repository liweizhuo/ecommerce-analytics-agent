"""Business-only evidence presentation; raw protocol metadata stays in execution details."""

import math

import pandas as pd
from analytics import category_name
from presentation import display_frame

METRICS = {
    "population_orders": ("范围内订单数", "单"),
    "orders": ("订单数", "单"),
    "delivered_orders": ("已送达订单", "单"),
    "delivered_item_value": ("已送达商品金额", "BRL"),
    "delivered_buyers": ("已送达买家", "人"),
    "transacted_products": ("有成交商品", "个"),
    "transacting_sellers": ("有成交商家", "家"),
    "sold_item_rows": ("商品明细项数", "项"),
    "rated_orders": ("有效评价订单", "单"),
    "low_orders": ("低评分订单", "单"),
    "late_eligible": ("可判断延迟订单", "单"),
    "late_orders": ("延迟订单", "单"),
    "canceled_orders": ("取消订单", "单"),
    "unavailable_orders": ("不可供货订单", "单"),
    "low_rate": ("低评分率", "ratio"),
    "late_rate": ("延迟率", "ratio"),
    "cancel_rate": ("取消率", "ratio"),
    "unavailable_rate": ("不可供货率", "ratio"),
    "review_coverage": ("评价覆盖率", "ratio"),
    "average_order_value": ("已送达客单价", "BRL"),
    "median_delivery_days": ("送达耗时中位数", "天"),
    "p90_delivery_days": ("送达耗时P90", "天"),
}
CORE = [
    "orders",
    "delivered_orders",
    "delivered_item_value",
    "delivered_buyers",
    "average_order_value",
    "low_rate",
    "late_rate",
    "median_delivery_days",
]
HIDDEN = {
    "scope",
    "seller_id_context",
    "calendar_days",
    "coverage_calendar_days",
    "possible_capture_collapse_months",
    "missing_delivered_amount",
    "comparison_allowed",
    "assessment",
    "rules",
    "direction",
    "change_status",
    "start",
    "end",
    "actual_start",
    "actual_end",
    "period",
    "latest_matching_order",
    "requested_start",
    "requested_end",
}


def missing(v):
    return v is None or isinstance(v, float) and (math.isnan(v) or math.isinf(v))


def format_value(value, unit, delta=False):
    if missing(value):
        return "—"
    sign = "+" if delta and value > 0 else ""
    if unit == "ratio":
        return f"{sign}{value:.2%}"
    if unit == "pp":
        return f"{sign}{value:.2f} 个百分点"
    if unit in ["BRL", "天"]:
        return f"{sign}{value:,.2f}" + (" BRL" if unit == "BRL" else " 天")
    return f"{sign}{value:,.0f}"


def period_window(row, check):
    # Accept old cached records, but never show a request end beyond platform records as observed.
    observed = check.get("observed_dates", {})
    start = row.get("actual_start") or max(row.get("start", ""), observed.get("start", ""))
    end = row.get("actual_end") or min(row.get("end", "9999"), observed.get("end", "9999"))
    return f"{start}—{end}" if start and end and start <= end else "无对应数据"


def period_view(data):
    check = data if data.get("kind") == "period_check" else data["period_check"]
    periods = {r["period"]: r for r in check.get("rows", [])}
    headers = {
        k: ("本期" if k == "current" else "对比期") + "（" + period_window(v, check) + "）" for k, v in periods.items()
    }
    result = {
        "title": "经营指标对比" if data.get("kind") == "period_comparison" else "期间经营概况",
        "caption": "",
        "table": pd.DataFrame(),
        "more": pd.DataFrame(),
        "notes": [],
        "comments": [],
        "resources": None,
    }
    filters = check.get("scope_filters", data.get("scope_filters", {}))
    category = filters.get("category", "全部")
    state = filters.get("state", "全部")
    result["caption"] = (
        (category_name(category) if category != "全部" else "全部品类")
        + " · "
        + (state if state != "全部" else "全部地区")
        + " · 按下单日期归属"
    )
    if filters.get("seller_id"):
        result["caption"] += " · 单商家订单"
    if data.get("kind") == "period_comparison":
        rows = []
        more = []
        for metric in data.get("rows", []):
            key = metric["metric"]
            label, unit = METRICS.get(key, (key, metric.get("unit", "")))
            row = {
                "经营指标": label,
                headers.get("current", "本期"): format_value(
                    metric["current"] if "无对应数据" not in headers.get("current", "") else None, unit
                ),
                headers.get("reference", "对比期"): format_value(
                    metric["reference"] if "无对应数据" not in headers.get("reference", "") else None, unit
                ),
            }
            row["变化"] = (
                format_value(metric.get("percentage_point_change"), "pp", True)
                if unit == "ratio"
                else format_value(metric.get("delta"), unit, True)
            )
            row["变化率"] = "—" if unit == "ratio" else format_value(metric.get("relative_change"), "ratio", True)
            (rows if key in CORE else more).append(row)
        result["table"] = pd.DataFrame(rows)
        result["more"] = pd.DataFrame(more)
        for key, name in [("low_rate", "低评分率"), ("late_rate", "延迟率")]:
            row = next((r for r in data["rows"] if r["metric"] == key), None)
            if row:
                a = row.get("current_numerator")
                b = row.get("current_denominator")
                c = row.get("reference_numerator")
                d = row.get("reference_denominator")
                result["notes"].append(
                    f"{name}：本期 {format_value(a, '单')}/{format_value(b, '单')}，对比期 {format_value(c, '单')}/{format_value(d, '单')}。"
                )
        result["notes"].append(
            "商品金额与客单价仅计已送达订单，不含运费；买家为已送达订单去重买家。比例变化用百分点，数量和金额变化率用百分比；变化按未四舍五入原值计算，可能与显示值相减有尾差。"
        )
    else:
        rows = []
        for key, p in periods.items():
            rows.append(
                {
                    "统计期间": headers[key],
                    "订单数": p.get("orders") if period_window(p, check) != "无对应数据" else None,
                    "已送达订单": p.get("delivered_orders") if period_window(p, check) != "无对应数据" else None,
                    "有效评价订单": p.get("rated_orders") if period_window(p, check) != "无对应数据" else None,
                    "可判断延迟订单": p.get("late_eligible") if period_window(p, check) != "无对应数据" else None,
                }
            )
        result["table"] = pd.DataFrame(rows)
    for key, p in periods.items():
        latest = p.get("latest_matching_order")
        window = period_window(p, check)
        if latest and latest != window.split("—")[-1]:
            result["notes"].append(
                ("本期" if key == "current" else "对比期")
                + "筛选后最后下单日期："
                + latest
                + "；表头为统计区间，不代表每天均有订单。"
            )
    codes = {x["code"] for x in check.get("issues", [])}
    if "possible_capture_collapse" in codes:
        result["notes"].append("2018年末部分月份记录稀疏；以上按现有记录统计，不补齐缺失日期或推算全年。")
    if any(x.startswith("sparse_") for x in codes):
        result["notes"].append("部分指标样本较少，结合表内分母解读。")
    return result


def contribution_view(data):
    check = data["period_check"]
    periods = {r["period"]: r for r in check["rows"]}
    metric = "订单数" if data.get("metric") == "orders" else "已送达商品金额"
    dimension = {"product": "商品", "seller": "商家", "state": "州", "city": "城市", "customer_type": "买家结构"}[
        data["dimension"]
    ]
    unit = "单" if data.get("metric") == "orders" else "BRL"
    table = []
    for row in data.get("rows", []):
        table.append(
            {
                dimension: row["group"],
                "本期": format_value(row["current"], unit),
                "对比期": format_value(row["reference"], unit),
                "增减贡献": format_value(row["delta"], unit, True),
            }
        )
    total = data.get("reconciliation")
    if total:
        table.append(
            {
                dimension: "总体合计",
                "本期": format_value(total["current"], unit),
                "对比期": format_value(total["reference"], unit),
                "增减贡献": format_value(total["delta"], unit, True),
            }
        )
    factors = []
    for row in data.get("factors", {}).get("rows", []):
        value_unit = (
            "单"
            if "数" in row["factor"]
            and ("买家数" in row["factor"] or "订单数" == row["factor"] or row["factor"] == "已送达订单数")
            else "BRL"
            if row["factor"] == "每项平均商品金额"
            else "decimal"
        )

        def fmt(v):
            return f"{v:,.4f}" if value_unit == "decimal" else format_value(v, value_unit)

        factors.append(
            {
                "拆解因素": row["factor"],
                "本期": fmt(row["current"]),
                "对比期": fmt(row["reference"]),
                "核算贡献": format_value(row["contribution"], "BRL" if unit == "BRL" else "decimal", True)
                if unit == "BRL"
                else f"{row['contribution']:+,.2f} 单",
            }
        )
    caption = (
        "本期 " + period_window(periods["current"], check) + "；对比期 " + period_window(periods["reference"], check)
    )
    return {
        "title": metric + "增减贡献 · " + dimension,
        "caption": caption,
        "table": pd.DataFrame(table),
        "more": pd.DataFrame(factors),
        "more_title": "数量因素拆解" if unit == "单" else "金额因素拆解",
        "notes": [
            data.get("note", ""),
            "各分组贡献合计已与总体变化核对；因素核算贡献可能为小数，不是实际订单条数。"
            if total and total["passed"]
            else "本次没有足够数据完成贡献对账。",
        ],
        "comments": [],
        "resources": None,
    }


def seller_view(data):
    scope = data["scope"]
    result = {
        "title": "商家表现与订单构成" if data["kind"] == "seller_profile" else "同类商家对照",
        "caption": data["seller_id"] + " · " + scope["start"] + "—" + scope["end"] + " · 单商家订单、全部状态",
        "table": pd.DataFrame(),
        "more": pd.DataFrame(),
        "notes": [data.get("note", "")],
        "comments": [],
        "resources": None,
    }
    if not data.get("available"):
        result["notes"].append(data.get("message", "尚无可用结果"))
        return result
    if data["kind"] == "seller_profile":
        x = data["summary"]
        result["table"] = pd.DataFrame(
            [
                {"经营指标": "订单数", "数值": str(x["orders"]) + " 单"},
                {"经营指标": "观察买家", "数值": str(x["buyers"]) + " 人"},
                {"经营指标": "每位买家订单数", "数值": f"{x['orders_per_buyer']:.2f} 单/人"},
                {"经营指标": "范围内多次购买买家", "数值": str(x["repeat_buyers"]) + " 人"},
                {"经营指标": "首次观察成交", "数值": x["observed_first_order"]},
                {"经营指标": "末次观察成交", "数值": x["observed_last_order"]},
            ]
        )
        rows = []
        for key, label in [("categories", "品类构成"), ("products", "商品构成")]:
            for row in data[key]["rows"]:
                rows.append(
                    {
                        "分析项": label,
                        "对象": category_name(row["group"]) if key == "categories" else row["group"],
                        "订单数": row["orders"],
                        "订单占比": f"{row['share']:.2%}",
                    }
                )
        for row in data["monthly"]:
            rows.append({"分析项": "月度订单", "对象": row["month"], "订单数": row["orders"], "订单占比": ""})
        result["more"] = pd.DataFrame(rows)
        result["more_title"] = "品类、商品及月度订单"
    else:
        result["caption"] += " · 主营品类：" + data["cohort_label"]
        result["notes"].append(data["cohort_definition"])
        result["notes"].append(
            "其他对照商家 " + str(data["peer_count"]) + " 家；目标在含自身的组内排名 " + str(data["target_rank"])
        )
        result["table"] = pd.DataFrame(
            [
                {
                    "商家": x["seller_id"],
                    "订单数": x["orders"],
                    "观察买家数": x["buyers"],
                    "每位买家订单数": round(x["orders_per_buyer"], 2),
                    "有成交月份数": x["observed_months"],
                }
                for x in data["rows"]
            ]
        )
    return result


def business_view(data):
    if data.get("kind") == "seller_group_profile":
        labels = {
            "seller_id": "商家",
            "orders": "订单数",
            "buyers": "观察买家数",
            "repeat_buyers": "期间多次购买买家数",
            "orders_per_buyer": "每位买家订单数",
            "observed_months": "有成交月份数",
            "orders_per_active_month": "每个活跃月订单数",
            "products": "有成交商品数",
            "categories": "有成交品类数",
        }
        comparison = data.get("comparison", {})
        scope = data.get("scope", {})
        table = pd.DataFrame(data.get("rows", [])).round(2).rename(columns=labels)
        more = pd.DataFrame(
            [
                {"指标": labels.get(k, k), "其他商家中位数": round(v, 2) if v is not None else None}
                for k, v in comparison.get("medians", {}).items()
            ]
        )
        return {
            "title": "商家群体经营对比",
            "caption": scope.get("start", "") + "—" + scope.get("end", "") + " · 单商家订单，含全部状态",
            "table": table,
            "more": more,
            "more_title": "其他商家描述性基准",
            "notes": [comparison.get("definition", ""), "商品数为有成交SKU；有成交月份不等于开店时长。"],
            "comments": [],
            "resources": None,
        }
    if data.get("kind") in ["seller_profile", "seller_peers"]:
        return seller_view(data)
    if data.get("kind") == "change_contributions":
        return contribution_view(data)
    if data.get("kind") in ["period_check", "period_comparison"]:
        return period_view(data)
    if data.get("kind") == "derived_period_comparison":
        rows = []
        for row in data.get("rows", []):
            rate = row["metric"].endswith("_rate") or row["metric"] == "share"

            def fmt(v):
                return "—" if v is None else (f"{v:.2%}" if rate else f"{v:,.2f}")

            rows.append(
                {
                    "分析对象": " · ".join(str(v) for v in row["dimension"].values()) or "整体",
                    "指标": METRICS.get(row["metric"], (row["metric"], ""))[0],
                    "对比期": fmt(row["reference"]),
                    "本期": fmt(row["current"]),
                    "差值": fmt(row["difference"]),
                    "变化率": "—" if row["relative_change"] is None else f"{row['relative_change']:.2%}",
                    "来源": row["reference_source"] + " → " + row["current_source"],
                }
            )
        caption = ""
        if data.get("rows"):
            first = data["rows"][0]
            a, b = first["reference_window"], first["current_window"]
            caption = "对比期 " + a["start"] + "—" + a["end"] + "；本期 " + b["start"] + "—" + b["end"]
        return {
            "title": "两期指标变化",
            "caption": caption,
            "table": pd.DataFrame(rows),
            "more": pd.DataFrame(),
            "notes": ["差值=本期−对比期；变化率=差值/对比期绝对值，基期为零时不计算。"],
            "comments": [],
            "resources": None,
        }

    result = {
        "title": {
            "summary": "经营概况",
            "ranking": "排名与样本量",
            "trend": "月度经营趋势",
            "delivery": "履约阶段",
            "ratings": "评分分布",
            "status": "订单状态",
            "payment": "支付记录",
            "repeat": "买家复购",
        }.get(data.get("intent"), "查询结果"),
        "caption": "",
        "table": pd.DataFrame(),
        "more": pd.DataFrame(),
        "notes": [],
        "comments": [],
        "resources": None,
    }
    scope = data.get("scope") or {}
    if scope:
        result["caption"] = (
            category_name(scope.get("category", "全部"))
            + " · "
            + scope.get("state", "全部")
            + " · "
            + scope.get("start", "")
            + "—"
            + scope.get("end", "")
        )
    if "sql" in data and scope:
        result["caption"] = "查询限制范围：" + result["caption"] + "；具体筛选以本次查询为准。"
    if "sample_count" in data and "matched_orders" in data:
        result["title"] = "顾客评论原文"
        result["comments"] = data.get("rows", [])
        result["notes"] = [
            f"符合条件的有文字评价 {data['matched_orders']:,} 单，本次查看 {data['sample_count']:,} 条样本；不代表全部顾客的诉求比例。"
        ]
        return result
    if data.get("source") == "Hugging Face public MCP":
        result["title"] = "外部公开资源"
        result["resources"] = "\n".join(r.get("text", "") for r in data.get("rows", []))
        return result
    rows = data.get("rows", [])
    if data.get("intent") == "summary" and rows:
        result["table"] = pd.DataFrame(
            [
                {"经营指标": METRICS[k][0], "数值": format_value(v, METRICS[k][1])}
                for k, v in rows[0].items()
                if k in METRICS
            ]
        )
    else:
        frame = pd.DataFrame(rows)
        frame = frame[[c for c in frame.columns if c not in HIDDEN and not str(c).startswith("_")]]
        result["table"] = display_frame(frame)
    if data.get("intent") in ["summary", "ranking", "trend"]:
        result["notes"].append(
            "低评分率=低评分订单/有效评价订单；延迟率=延迟订单/可判断延迟订单。商品金额仅计已送达，不含运费。"
        )
    if data.get("intent") == "delivery":
        result["notes"].append("各阶段分别按有效时间对计算，样本量不同；阶段中位数不可相加。")
    if data.get("intent") == "payment":
        result["notes"].append("支付记录金额不是退款后净收入；同一订单可能使用多种支付方式。")
    if data.get("truncated"):
        result["notes"].append("表格仅含本次返回结果，未返回记录不视为零。")
    return result

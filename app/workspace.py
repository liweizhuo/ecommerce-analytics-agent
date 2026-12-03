"""Module summaries, primary charts and explicit detail datasets for the redesigned workspace."""

import numpy as np
import pandas as pd
import plotly.express as px
from analytics import (
    category_name,
    category_sales,
    delivery_stages,
    diagnostics,
    grouped,
    monthly,
    payment_stats,
    product_sales,
    repeat_customers,
    review_delivery,
    seller_sales,
    subset_rows,
    summary,
)
from deep_analytics import customer_frame
from presentation import money, number, pct

DESCRIPTIONS = {
    "经营总览": "先判断经营规模与体验变化，再定位需要深入检查的方向。",
    "订单状态分析": "查看取消、不可供货与其他历史状态，定位异常集中群体。",
    "履约分析": "沿审批、发运、运输到送达，检查承诺兑现与耗时长尾。",
    "客户反馈分析": "结合评分分布与客户原文，区分体验信号和证据不足。",
    "商品与品类分析": "分开观察销售贡献、价格结构与订单评价。",
    "商家分析": "把商家规模、集中度、履约与评价放在同一视野。",
    "地区分析": "从客户州到城市与州际线路，检查地域结构差异。",
    "客户与复购分析": "在明确观察窗口内，查看购买频次、队列与客户价值结构。",
    "支付与运费分析": "理解支付与分期结构，核查运费负担和订单体验。",
    "综合诊断": "合并多个方向的信号，按证据安排下一步核查。",
}


def metrics(module, o, items, payments, end, n):
    s = summary(o)
    common = [
        ("订单数", number(s["orders"]), "当前筛选的全部订单状态"),
        (
            "已送达商品金额",
            money(s["delivered_item_value"]),
            f"实际 R$ {s['delivered_item_value']:,.2f}；M表示百万；非净收入或利润",
        ),
        (
            "已送达客单价",
            money(s["delivered_item_value"] / s["item_value_orders"]) if s["item_value_orders"] else "—",
            "有商品金额的已送达订单",
        ),
        ("有效评价覆盖", pct(s["review_coverage"]), "有效评价订单 / 全部订单"),
    ]
    if module == "经营总览":
        return common
    if module == "订单状态分析":
        return [
            ("取消订单", number(s["canceled_orders"]), f"占全部订单{pct(s['cancel_rate'])}"),
            ("不可供货订单", number(s["unavailable_orders"]), f"占全部订单{pct(s['unavailable_rate'])}"),
            ("已送达比例", pct(s["delivered_orders"] / s["orders"]), "已送达 / 全部订单"),
            (
                "其他未送达状态",
                number((~o.order_status.isin(["delivered", "canceled", "unavailable"])).sum()),
                "最终历史状态，不按今天判断逾期",
            ),
        ]
    if module == "履约分析":
        return [
            ("延迟送达比例", pct(s["late_rate"]), f"履约有效分母{s['late_eligible']:,}单"),
            (
                "送达中位数",
                f"{s['median_delivery_days']:.1f} 天" if pd.notna(s["median_delivery_days"]) else "—",
                "有效已送达订单",
            ),
            ("延迟订单", number(s["late_orders"]), "实际送达日期晚于预计日期"),
            (
                "履约有效覆盖",
                pct(s["late_eligible"] / s["delivered_orders"]) if s["delivered_orders"] else "—",
                "可判断延迟 / 已送达订单",
            ),
        ]
    if module == "客户反馈分析":
        return [
            ("有效评价订单", number(s["rated_orders"]), "每订单最新有效评分"),
            ("低评分比例", pct(s["low_rate"]), "1—2星 / 有效1—5星评价"),
            ("评价覆盖率", pct(s["review_coverage"]), "未评价不等于满意"),
            ("有正文评价", number(s["text_orders"]), "非空葡语原文，未进行主题分类"),
        ]
    if module == "商品与品类分析":
        return [
            ("涉及商品", number(subset_rows(items, o).product_id.nunique()), "当前窗口全部状态"),
            common[1],
            ("单一品类订单", number(o.category_count.eq(1).sum()), "订单评价的可归集范围"),
            ("多品类订单", number(o.category_count.gt(1).sum()), "不强行分摊整单评价"),
        ]
    if module == "商家分析":
        sale = seller_sales(items, o)
        share = (
            sale.head(10)["商品金额"].sum() / sale["商品金额"].sum() if len(sale) and sale["商品金额"].sum() else np.nan
        )
        return [
            ("涉及商家", number(subset_rows(items, o).seller_id.nunique()), "含多商家订单"),
            ("头部10商家金额占比", pct(share), "按真实商品明细金额"),
            ("单商家订单", number(o.seller_count.eq(1).sum()), "评价和履约归集范围"),
            ("多商家订单", number(o.seller_count.gt(1).sum()), "排除整单评价归责"),
        ]
    if module == "地区分析":
        return [
            ("客户所在州", number(o.customer_state.nunique()), "按客户收货州"),
            common[0],
            ("低评分比例", pct(s["low_rate"]), f"有效评价{s['rated_orders']:,}单"),
            ("延迟送达比例", pct(s["late_rate"]), f"履约有效{s['late_eligible']:,}单"),
        ]
    if module == "客户与复购分析":
        r, _ = repeat_customers(o, end)
        return [
            ("已送达买家", number(r["buyers"]), "customer_unique_id去重"),
            ("窗口内复购买家", number(r["repeat_buyers"]), "窗口内至少2个已送达订单"),
            ("窗口内复购比例", pct(r["repeat_rate"]), "不是生命周期复购"),
            ("30天复购比例", pct(r["repeat_30_rate"]), f"完整30天观察期买家{r['mature_buyers']:,}位"),
        ]
    if module == "支付与运费分析":
        p = subset_rows(payments, o)
        valid = o[o.item_value.notna() & o.freight_value.notna()]
        den = (valid.item_value + valid.freight_value).sum()
        return [
            (
                "支付记录金额",
                money(p.payment_value.sum()),
                f"实际 R$ {p.payment_value.sum():,.2f}；M表示百万；含取消订单，非净收款",
            ),
            ("支付记录数", number(len(p)), "一单可有多条支付记录"),
            ("运费合计", money(valid.freight_value.sum()), f"实际 R$ {valid.freight_value.sum():,.2f}；M表示百万"),
            ("整体运费占比", pct(valid.freight_value.sum() / den) if den else "—", "总运费 /（总商品金额+总运费）"),
        ]
    flags = o.low_score.fillna(False) | o.is_late.fillna(False) | o.order_status.isin(["canceled", "unavailable"])
    return [
        ("有检查信号的订单", number(flags.sum()), "低评分、延迟、取消、不可供货去重并集"),
        ("低评分比例", pct(s["low_rate"]), f"有效评价分母{s['rated_orders']:,}"),
        ("取消＋不可供货", number(s["canceled_orders"] + s["unavailable_orders"]), "状态信号，缺少原因字段"),
        ("延迟送达比例", pct(s["late_rate"]), f"履约有效分母{s['late_eligible']:,}"),
    ]


def primary_charts(module, o, items, payments, end, n):
    m = monthly(o)
    charts = []
    if module == "经营总览":
        charts.append(
            (
                "订单规模",
                px.line(m, x="month", y="orders", markers=True, labels={"month": "购买月份", "orders": "订单数"}),
                "按下单月份分组，首尾月份可能不完整。",
            )
        )
        t = m[["month", "low_rate", "late_rate"]].copy()
        t.loc[m.rated_orders.lt(n), "low_rate"] = np.nan
        t.loc[m.late_eligible.lt(n), "late_rate"] = np.nan
        t = t.rename(columns={"low_rate": "低评分比例", "late_rate": "延迟比例"})
        charts.append(
            (
                "体验趋势",
                px.line(
                    t, x="month", y=["低评分比例", "延迟比例"], labels={"month": "购买月份", "value": "比例"}
                ).update_yaxes(tickformat=".0%"),
                "仅画分母达到门槛的月份，两条曲线分母不同。",
            )
        )
    elif module == "订单状态分析":
        x = o.loc[o.order_status.ne("delivered")].groupby("status_label").size().reset_index(name="订单数")
        charts.append(
            (
                "未送达状态构成",
                px.bar(x, x="status_label", y="订单数", labels={"status_label": "状态"}),
                "历史状态组成，不是转化漏斗。",
            )
        )
        t = m[["month", "cancel_rate", "unavailable_rate"]].copy()
        t.loc[m.orders.lt(n), ["cancel_rate", "unavailable_rate"]] = np.nan
        t = t.rename(columns={"cancel_rate": "取消比例", "unavailable_rate": "不可供货比例"})
        charts.append(
            (
                "异常状态趋势",
                px.line(
                    t, x="month", y=["取消比例", "不可供货比例"], labels={"month": "购买月份", "value": "比例"}
                ).update_yaxes(tickformat=".1%"),
                "以各月全部订单为分母。",
            )
        )
    elif module == "履约分析":
        d = delivery_stages(o).iloc[:3]
        charts.append(
            (
                "分阶段耗时",
                px.bar(d, x="阶段", y=["中位数（天）", "P90（天）"], barmode="group", labels={"value": "天数"}),
                "阶段分母不同，中位数不能相加。",
            )
        )
        d = o.loc[o.delivery_days.notna(), ["delivery_days"]]
        charts.append(
            (
                "送达耗时分布",
                px.histogram(d, x="delivery_days", nbins=45, labels={"delivery_days": "天数"}),
                "保留长尾，不只看平均表现。",
            )
        )
    elif module == "客户反馈分析":
        x = o[o.valid_review.fillna(False)].groupby("review_score").size().reset_index(name="评价订单")
        charts.append(
            (
                "评分分布",
                px.bar(x, x="review_score", y="评价订单", labels={"review_score": "星级"}),
                "每订单保留最新评价，未评价不代表满意。",
            )
        )
        t = m.copy()
        t.loc[t.rated_orders.lt(n), "low_rate"] = np.nan
        charts.append(
            (
                "低评分趋势",
                px.line(
                    t, x="month", y="low_rate", labels={"month": "购买月份", "low_rate": "低评分比例"}
                ).update_yaxes(tickformat=".0%"),
                "只显示有效评价分母达到门槛的月份。",
            )
        )
    elif module == "商品与品类分析":
        x = category_sales(items, o).head(10)
        x["品类"] = x.category.map(category_name)
        charts.append(
            (
                "品类商品金额 Top 10",
                px.bar(x, x="商品金额", y="品类", orientation="h").update_yaxes(categoryorder="total ascending"),
                "只计已送达明细，不是品类净利润。",
            )
        )
        x = subset_rows(items, o[o.order_status.eq("delivered")])
        charts.append(
            (
                "商品单价分布",
                px.histogram(x, x="price", nbins=45, labels={"price": "商品单价（BRL）"}),
                "商品明细口径，保留原始高价长尾。",
            )
        )
    elif module == "商家分析":
        x = seller_sales(items, o).head(10).copy()
        x["商家"] = x.seller_id.str.slice(0, 8) + "…"
        charts.append(
            (
                "商家商品金额 Top 10",
                px.bar(x, x="商品金额", y="商家", orientation="h", hover_data=["seller_id"]).update_yaxes(
                    categoryorder="total ascending"
                ),
                "短ID仅用于显示，悬停可查看完整ID。",
            )
        )
        g = grouped(o[o.seller_count.eq(1)], "single_seller_id", n)
        g = g[g.rated_orders.ge(n)]
        charts.append(
            (
                "规模与低评分",
                px.scatter(
                    g,
                    x="rated_orders",
                    y="low_rate",
                    hover_name="group",
                    labels={"rated_orders": "有效评价订单", "low_rate": "低评分比例"},
                ).update_yaxes(tickformat=".0%"),
                "只比较有效评价样本达标的单商家订单。",
            )
        )
    elif module == "地区分析":
        g = grouped(o, "customer_state", n)
        x = g.sort_values("orders", ascending=False).head(10)
        charts.append(
            (
                "客户州订单 Top 10",
                px.bar(x, x="group", y="orders", labels={"group": "客户州", "orders": "订单数"}),
                "以客户所在州统计。",
            )
        )
        x = g[g.rated_orders.ge(n)].sort_values("low_rate", ascending=False).head(10)
        charts.append(
            (
                "客户州低评分 Top 10",
                px.bar(x, x="group", y="low_rate", labels={"group": "客户州", "low_rate": "低评分比例"}).update_yaxes(
                    tickformat=".0%"
                ),
                "与订单规模结合看，不直接判定地区效应。",
            )
        )
    elif module == "客户与复购分析":
        _, c = repeat_customers(o, end)
        fig = (
            px.line(c, x="首购月份（窗口内）", y="30天复购率", markers=True).update_yaxes(tickformat=".1%")
            if len(c)
            else px.line()
        )
        charts.append(("成熟队列30天复购", fig, "仅纳入有完整30天观察期的窗口内买家。"))
        c = customer_frame(o, end)
        c["购买次数"] = (
            pd.cut(c["订单数"], [0, 1, 2, 3, np.inf], labels=["1次", "2次", "3次", "≥4次"]).astype("string")
            if len(c)
            else pd.Series(dtype="string")
        )
        x = c.groupby("购买次数").size().reset_index(name="买家数")
        charts.append(("窗口内购买频次", px.bar(x, x="购买次数", y="买家数"), "只反映筛选窗口，不是全部生命周期。"))
    elif module == "支付与运费分析":
        x = payment_stats(payments, o)
        charts.append(
            (
                "支付记录金额结构",
                px.bar(x, x="payment_type", y="支付金额", labels={"payment_type": "支付方式"}),
                "多支付订单可有多条记录，不等于净收入。",
            )
        )
        x = o[o.freight_share.notna()]
        charts.append(
            (
                "订单运费占比分布",
                px.histogram(
                    x, x="freight_share", nbins=35, labels={"freight_share": "运费 /（商品金额＋运费）"}
                ).update_xaxes(tickformat=".0%"),
                "按有商品明细的订单计算。",
            )
        )
    else:
        s = summary(o)
        x = pd.DataFrame(
            {
                "信号": ["低评分", "延迟送达", "取消", "不可供货"],
                "订单数": [s["low_orders"], s["late_orders"], s["canceled_orders"], s["unavailable_orders"]],
            }
        )
        charts.append(("检查信号规模", px.bar(x, x="信号", y="订单数"), "同一订单可能多种信号，数量不可直接相加。"))
        g = grouped(o[o.category_count.eq(1)], "single_category", n)
        g["品类"] = g["group"].map(category_name)
        g = g.head(10)
        charts.append(
            (
                "品类低评分贡献",
                px.bar(g, x="low_orders", y="品类", orientation="h", labels={"low_orders": "低评分订单"}).update_yaxes(
                    categoryorder="total ascending"
                ),
                "按涉及订单安排核查，不是因果损失排名。",
            )
        )
    return charts


def detail_datasets(module, o, items, payments, end, n):
    if module == "经营总览":
        return {"月度指标": monthly(o)}
    if module == "订单状态分析":
        return {
            "状态分布": o.groupby("status_label").size().reset_index(name="订单数"),
            "地区状态指标": grouped(o, "customer_state", n),
        }
    if module == "履约分析":
        return {"履约阶段": delivery_stages(o), "地区履约": grouped(o, "customer_state", n)}
    if module == "客户反馈分析":
        return {
            "配送分组与评分": review_delivery(o),
            "品类评价": grouped(o[o.category_count.eq(1)], "single_category", n),
        }
    if module == "商品与品类分析":
        return {
            "品类销售": category_sales(items, o),
            "商品销售": product_sales(items, o),
            "单一品类体验": grouped(o[o.category_count.eq(1)], "single_category", n),
        }
    if module == "商家分析":
        return {
            "单商家订单表现": grouped(o[o.seller_count.eq(1)], "single_seller_id", n),
            "商家销售明细": seller_sales(items, o),
        }
    if module == "地区分析":
        cross = o[o.seller_count.eq(1) & o.seller_state.notna() & o.customer_state.notna()].copy()
        cross["route_type"] = np.where(cross.seller_state.eq(cross.customer_state), "同州", "跨州")
        return {"客户州指标": grouped(o, "customer_state", n), "同州与跨州": grouped(cross, "route_type", 1)}
    if module == "客户与复购分析":
        return {"买家队列": repeat_customers(o, end)[1], "客户购买结构": customer_frame(o, end)}
    if module == "支付与运费分析":
        p = subset_rows(payments, o)
        x = (
            p.groupby("installments", dropna=False)
            .agg(支付记录数=("order_id", "size"), 涉及订单=("order_id", "nunique"), 支付金额=("payment_value", "sum"))
            .reset_index()
        )
        return {"支付方式结构": payment_stats(payments, o), "分期结构": x}
    return {"多方向检查清单": diagnostics(o, n)}

"""Business-driven extended analyses. All rates disclose samples; no model inference."""

from itertools import combinations

import numpy as np
import pandas as pd
from analytics import STATUS, category_name, category_sales, grouped, monthly, rate, seller_sales, subset_rows, summary

FIELDS = {
    "group": "分析对象",
    "orders": "订单数",
    "delivered_orders": "已送达订单",
    "delivered_item_value": "已送达商品金额",
    "rated_orders": "有效评价订单",
    "low_orders": "低评分订单",
    "low_rate": "低评分比例",
    "late_eligible": "履约有效订单",
    "late_orders": "延迟订单",
    "late_rate": "延迟比例",
    "cancel_rate": "取消比例",
    "canceled_orders": "取消订单",
    "unavailable_orders": "不可供货订单",
    "unavailable_rate": "不可供货比例",
    "review_coverage": "评价覆盖率",
    "median_delivery_days": "送达中位数（天）",
    "text_orders": "有正文评价",
}


def section(title, question, df, kind=None, x=None, y=None, color=None, note=""):
    return dict(title=title, question=question, table=df, kind=kind, x=x, y=y, color=color, note=note)


def group(o, key, n):
    return grouped(o, key, n).rename(columns=FIELDS)


def band(o, column, bins, labels, name):
    d = o.copy()
    d[name] = pd.cut(pd.to_numeric(d[column], errors="coerce"), bins=bins, labels=labels, include_lowest=True).astype(
        "string"
    )
    return d


def wilson(k, n):
    k = np.asarray(k, dtype=float)
    n = np.asarray(n, dtype=float)
    safe = np.where(n > 0, n, np.nan)
    p = k / safe
    z = 1.96
    middle = (p + z * z / (2 * safe)) / (1 + z * z / safe)
    delta = z * np.sqrt(p * (1 - p) / safe + z * z / (4 * safe * safe)) / (1 + z * z / safe)
    return middle - delta, middle + delta


def risk_groups(o, key, n):
    g = group(o, key, n)
    g = g[g["有效评价订单"].ge(n)].copy()
    g["95%下限"], g["95%上限"] = wilson(g["低评分订单"], g["有效评价订单"])
    base = summary(o)["low_rate"]
    g["较同口径总体差（百分点）"] = (g["低评分比例"] - base) * 100
    g["低评分贡献占比"] = g["低评分订单"] / max(1, summary(o)["low_orders"])
    return g.sort_values("低评分订单", ascending=False)


def complete_month_changes(o, start, end, n):
    m = monthly(o).rename(columns={"month": "月份", **FIELDS})
    if m.empty:
        return m
    periods = pd.PeriodIndex(m["月份"], freq="M")
    m["完整日历月"] = (periods.start_time >= pd.Timestamp(start)) & (periods.end_time.normalize() <= pd.Timestamp(end))
    prev = m.shift(1)
    adj = periods.astype("int64").to_numpy() - np.roll(periods.astype("int64").to_numpy(), 1) == 1
    adj[0] = False
    comparable = m["完整日历月"] & prev["完整日历月"].eq(True) & m["订单数"].ge(n) & prev["订单数"].ge(n) & adj
    for field, new in [("订单数", "订单环比"), ("已送达商品金额", "金额环比")]:
        m[new] = ((m[field] / prev[field].replace(0, np.nan)) - 1).where(comparable)
    m["低评分变化（百分点）"] = ((m["低评分比例"] - prev["低评分比例"]) * 100).where(
        comparable & m["有效评价订单"].ge(n) & prev["有效评价订单"].ge(n)
    )
    m["可比月份"] = comparable
    return m[
        [
            "月份",
            "完整日历月",
            "可比月份",
            "订单数",
            "订单环比",
            "已送达商品金额",
            "金额环比",
            "低评分比例",
            "低评分变化（百分点）",
        ]
    ]


def customer_frame(o, end):
    d = o[o.order_status.eq("delivered")].copy()
    columns = [
        "客户ID",
        "订单数",
        "商品金额",
        "最近购买",
        "首次购买",
        "距窗口结束天数",
        "R分",
        "F分",
        "M分",
        "客户分层",
    ]
    if d.empty:
        return pd.DataFrame(columns=columns)
    c = (
        d.groupby("customer_unique_id")
        .agg(
            订单数=("order_id", "nunique"),
            商品金额=("item_value", "sum"),
            最近购买=("purchased_at", "max"),
            首次购买=("purchased_at", "min"),
        )
        .reset_index()
        .rename(columns={"customer_unique_id": "客户ID"})
    )
    c["距窗口结束天数"] = (pd.Timestamp(end).normalize() - c["最近购买"].dt.normalize()).dt.days
    for source, target, reverse in [
        ("距窗口结束天数", "R分", True),
        ("订单数", "F分", False),
        ("商品金额", "M分", False),
    ]:
        score = np.ceil(c[source].rank(method="average", pct=True) * 5).clip(1, 5).astype(int)
        c[target] = 6 - score if reverse else score
    c["客户分层"] = np.select(
        [
            c["订单数"].ge(2) & c["M分"].ge(4),
            c["距窗口结束天数"].le(30) & c["订单数"].eq(1),
            c["距窗口结束天数"].gt(90),
        ],
        ["多次高额购买", "近期一次购买", "超过90天未再购"],
        default="其他窗口买家",
    )
    return c


def repeat_horizons(o, end, horizons=(7, 30, 60, 90)):
    d = o[o.order_status.eq("delivered")].sort_values(["purchased_at", "order_id"])
    records = []
    if d.empty:
        return pd.DataFrame(columns=["观察期（天）", "成熟买家", "复购买家", "复购比例"])
    first = d.groupby("customer_unique_id").purchased_at.min().rename("first")
    events = d[["customer_unique_id", "purchased_at"]].join(first, on="customer_unique_id")
    cutoff = pd.Timestamp(end) + pd.Timedelta(days=1)
    for days in horizons:
        mature = set(first[first + pd.Timedelta(days=days) < cutoff].index)
        follow = set(
            events.loc[
                events.purchased_at.gt(events["first"])
                & events.purchased_at.le(events["first"] + pd.Timedelta(days=days)),
                "customer_unique_id",
            ]
        )
        k = len(mature & follow)
        records.append({"观察期（天）": days, "成熟买家": len(mature), "复购买家": k, "复购比例": rate(k, len(mature))})
    return pd.DataFrame(records)


def cohort_activity(o, end, max_age=6):
    d = o[o.order_status.eq("delivered")][["customer_unique_id", "purchased_at"]].copy()
    if d.empty:
        return pd.DataFrame()
    d["month"] = d.purchased_at.dt.to_period("M")
    first = d.groupby("customer_unique_id")["month"].min()
    d = d.join(first.rename("cohort"), on="customer_unique_id")
    d["age"] = d["month"].astype("int64") - d["cohort"].astype("int64")
    sizes = first.value_counts()
    records = []
    for cohort, size in sizes.sort_index().items():
        for age in range(max_age + 1):
            mature = (cohort + age).end_time.normalize() <= pd.Timestamp(end)
            k = d.loc[d.cohort.eq(cohort) & d.age.eq(age), "customer_unique_id"].nunique()
            records.append(
                {
                    "首购月份（窗口内）": str(cohort),
                    "购买月龄": f"M{age}",
                    "队列买家": size,
                    "活跃买家": k if mature else np.nan,
                    "购买活跃比例": rate(k, size) if mature else np.nan,
                }
            )
    return pd.DataFrame(records)


def deep_sections(module, o, items, payments, start, end, min_orders=100):
    result = []

    def add(*a, **kw):
        return result.append(section(*a, **kw))

    if module == "经营总览":
        changes = complete_month_changes(o, start, end, min_orders)
        add(
            "月度变化与可比性",
            "规模变化来自订单数还是客单表现？",
            changes,
            "line",
            "月份",
            "订单数",
            note="只对相邻、完整且两个月订单数均达到门槛的月份计算环比；评价变化还要求评价分母达标。",
        )
        d = o.assign(
            星期=o.purchased_at.dt.dayofweek.map(
                dict(enumerate(["周一", "周二", "周三", "周四", "周五", "周六", "周日"]))
            ),
            小时=o.purchased_at.dt.hour,
        )
        h = d.groupby(["星期", "小时"]).size().reset_index(name="订单数")
        add(
            "下单节奏",
            "一周与一天中的订单集中在哪里？",
            h,
            "heatmap",
            "小时",
            "星期",
            "订单数",
            note="原始数据时间没有明确时区信息，不自动换算成北京时间；不能推断营业时段因果。",
        )
        cat = category_sales(items, o).copy()
        cat["累计金额占比"] = cat["商品金额"].cumsum() / cat["商品金额"].sum() if cat["商品金额"].sum() else np.nan
        cat["品类"] = cat.category.map(category_name)
        add(
            "品类贡献与集中度",
            "经营规模是否依赖少数品类？",
            cat[["品类", "订单数", "商品金额", "累计金额占比"]],
            "bar",
            "品类",
            "商品金额",
            note="金额按明细可加总；多品类订单数不能跨品类相加。",
        )
        d = band(
            o,
            "item_value",
            [-np.inf, 50, 100, 200, 500, np.inf],
            ["≤50", "50—100", "100—200", "200—500", ">500"],
            "订单商品金额带（BRL）",
        )
        g = group(d, "订单商品金额带（BRL）", 1)
        add(
            "订单结构",
            "不同金额带的规模、状态与体验有什么差异？",
            g[["分析对象", "订单数", "已送达商品金额", "有效评价订单", "低评分比例", "取消比例"]],
            "bar",
            "分析对象",
            "订单数",
        )
    elif module == "订单状态分析":
        d = o.assign(异常状态=o.order_status.isin(["canceled", "unavailable"]))
        scope = d[d.category_count.eq(1)]
        g = group(scope, "single_category", min_orders)
        g["分析对象"] = g["分析对象"].map(category_name)
        add(
            "品类异常状态",
            "哪些品类取消或不可供货较多？",
            g[["分析对象", "订单数", "取消订单", "取消比例", "不可供货订单", "不可供货比例"]],
            "bar",
            "分析对象",
            "取消订单",
            note="多品类订单排除整单归责；无具体取消与不可供货原因。",
        )
        x = d.groupby(["order_month", "status_label"]).size().reset_index(name="订单数")
        x["状态占比"] = x["订单数"] / x.groupby("order_month")["订单数"].transform("sum")
        x = x.rename(columns={"order_month": "月份", "status_label": "状态"})
        add(
            "状态结构变化",
            "月度异常是规模增加还是比例变化？",
            x,
            "line",
            "月份",
            "状态占比",
            "状态",
            note="这是历史最终状态组成，不是可按顺序相乘的转化漏斗。",
        )
        x = (
            o.groupby("status_label")
            .agg(
                订单数=("order_id", "size"),
                有商品明细订单=("item_value", "count"),
                已记录商品金额=("item_value", "sum"),
                有效评价订单=("review_score", "count"),
            )
            .reset_index()
            .rename(columns={"status_label": "状态"})
        )
        x["明细覆盖率"] = x["有商品明细订单"] / x["订单数"]
        add(
            "异常规模与数据覆盖",
            "异常订单是否有足够商品金额和评价数据？",
            x,
            "bar",
            "状态",
            "订单数",
            note="已记录商品金额不是损失金额，取消记录可能缺少商品明细。",
        )
        g = group(o[o.seller_count.eq(1)], "single_seller_id", min_orders)
        add(
            "商家状态检查",
            "哪些单商家订单需要进一步核查？",
            g[["分析对象", "订单数", "取消订单", "取消比例", "不可供货订单", "不可供货比例"]],
            "bar",
            "分析对象",
            "取消订单",
        )
    elif module == "履约分析":
        eligible = o[o.is_late.notna()].copy()
        eligible["交付偏差"] = pd.cut(
            eligible.delay_calendar_days,
            [-np.inf, -7, -1, 0, 3, 7, 14, np.inf],
            labels=["提前≥7天", "提前1—6天", "当天送达", "延迟1—3天", "延迟4—7天", "延迟8—14天", "延迟>14天"],
        ).astype("string")
        g = group(eligible, "交付偏差", 1)
        add(
            "承诺兑现分布",
            "偏离预计送达的程度有多大？",
            g[["分析对象", "订单数", "有效评价订单", "低评分比例"]],
            "bar",
            "分析对象",
            "订单数",
            note="按日历日期差计算；同一天不同小时不算延迟。",
        )
        d = o[o.order_status.eq("delivered")].copy()
        d["预计承诺天数"] = (d.estimated_at.dt.normalize() - d.purchased_at.dt.normalize()).dt.days
        d = d[d["预计承诺天数"].ge(0)].copy()
        d["承诺天数带"] = pd.cut(
            d["预计承诺天数"], [-1, 7, 14, 21, 30, np.inf], labels=["≤7天", "8—14天", "15—21天", "22—30天", ">30天"]
        ).astype("string")
        g = group(d, "承诺天数带", 1)
        add(
            "承诺与实际表现",
            "较长承诺是否意味着更长实际送达或更低延迟率？",
            g[["分析对象", "订单数", "履约有效订单", "延迟比例", "送达中位数（天）", "低评分比例"]],
            "bar",
            "分析对象",
            "延迟比例",
            note="排除缺失或负承诺时长；比较为描述性关联。",
        )
        d = o[o.seller_count.eq(1) & o.seller_state.notna() & o.customer_state.notna()].copy()
        d["州际线路"] = d.seller_state + " → " + d.customer_state
        g = group(d, "州际线路", min_orders)
        add(
            "州际线路",
            "哪些商家州到客户州线路值得检查？",
            g[["分析对象", "订单数", "履约有效订单", "延迟订单", "延迟比例", "送达中位数（天）"]],
            "bar",
            "分析对象",
            "延迟订单",
            note="仅单商家订单；没有承运商或真实运输路径。",
        )
        x = (
            o.loc[o.delivery_days.notna(), ["order_month", "delivery_days"]]
            .groupby("order_month")
            .delivery_days.agg(
                有效订单="count", 中位数="median", P90=lambda v: v.quantile(0.9), P95=lambda v: v.quantile(0.95)
            )
            .reset_index()
            .rename(columns={"order_month": "月份"})
        )
        add(
            "长尾与稳定性",
            "平均之外，最慢的一批订单是否恶化？",
            x,
            "line",
            "月份",
            ["中位数", "P90", "P95"],
            note="各月份按下单队列，末期可能不完整；小样本需要结合有效订单数。",
        )
    elif module == "客户反馈分析":
        x = (
            o[o.valid_review.fillna(False)]
            .groupby(["status_label", "review_score"])
            .size()
            .reset_index(name="评价订单")
        )
        x["状态内评分占比"] = x["评价订单"] / x.groupby("status_label")["评价订单"].transform("sum")
        x = x.rename(columns={"status_label": "状态", "review_score": "星级"})
        add(
            "状态与评分结构",
            "低评分是否集中在某些订单状态？",
            x,
            "bar",
            "状态",
            "状态内评分占比",
            "星级",
            note="只反映留有有效评价的订单，不代表全部客户。",
        )
        v = o[o.valid_review.fillna(False)].copy()
        x = (
            v.groupby("review_score")
            .agg(有效评价=("order_id", "size"), 有正文=("has_text", "sum"))
            .reset_index()
            .rename(columns={"review_score": "星级"})
        )
        x["正文覆盖率"] = x["有正文"] / x["有效评价"]
        add(
            "表达偏差",
            "不同评分的客户是否同样愿意写评论？",
            x,
            "bar",
            "星级",
            "正文覆盖率",
            note="正文覆盖不同会影响语义分析样本，不能只看有文字客户就代表全体。",
        )
        g = risk_groups(o[o.category_count.eq(1)], "single_category", min_orders)
        g["分析对象"] = g["分析对象"].map(category_name)
        add(
            "品类评价可靠性",
            "较高低评分比例是否有足够样本支撑？",
            g[
                [
                    "分析对象",
                    "有效评价订单",
                    "低评分订单",
                    "低评分比例",
                    "95%下限",
                    "95%上限",
                    "较同口径总体差（百分点）",
                ]
            ],
            "scatter",
            "有效评价订单",
            "低评分比例",
            note="Wilson 95%区间为探索性估计，未调整客户/商家聚类和多重比较，不作为显著性或因果结论。",
        )
        d = band(
            o,
            "item_value",
            [-np.inf, 50, 100, 200, 500, np.inf],
            ["≤50", "50—100", "100—200", "200—500", ">500"],
            "金额带（BRL）",
        )
        g = group(d, "金额带（BRL）", 1)
        add(
            "价格与体验切片",
            "不同金额订单的评价和履约有什么差异？",
            g[["分析对象", "订单数", "有效评价订单", "评价覆盖率", "低评分比例", "延迟比例"]],
            "bar",
            "分析对象",
            "低评分比例",
            note="未控制品类、地区、运费；金额与评分关联不能解释为价格效应。",
        )
    elif module == "商品与品类分析":
        sale = category_sales(items, o)
        sale["累计金额占比"] = sale["商品金额"].cumsum() / sale["商品金额"].sum() if sale["商品金额"].sum() else np.nan
        sale["品类"] = sale.category.map(category_name)
        add(
            "品类贡献",
            "哪些品类贡献主要商品金额？",
            sale[["品类", "订单数", "明细项数", "商品金额", "累计金额占比"]],
            "bar",
            "品类",
            "商品金额",
        )
        x = subset_rows(items, o).merge(o[["order_id", "order_status"]], on="order_id", validate="many_to_one")
        x = x[x.order_status.eq("delivered")].copy()
        x["单价带（BRL）"] = pd.cut(
            x.price,
            [-np.inf, 25, 50, 100, 200, 500, np.inf],
            labels=["≤25", "25—50", "50—100", "100—200", "200—500", ">500"],
        ).astype("string")
        price = (
            x.groupby("单价带（BRL）", dropna=False)
            .agg(
                明细项数=("order_id", "size"),
                涉及订单=("order_id", "nunique"),
                商品金额=("price", "sum"),
                单价中位数=("price", "median"),
            )
            .reset_index()
        )
        add(
            "商品价格结构",
            "销售由低价高频还是高价商品贡献？",
            price,
            "bar",
            "单价带（BRL）",
            "商品金额",
            note="按商品明细项计数，没有独立quantity字段；订单跨价格带可能重复出现。",
        )
        products_per_order = subset_rows(items, o).groupby("order_id").product_id.nunique()
        single_ids = products_per_order[products_per_order.eq(1)].index
        mapping = subset_rows(items, o)
        mapping = mapping[mapping.order_id.isin(single_ids)].drop_duplicates("order_id")[["order_id", "product_id"]]
        d = o.merge(mapping, on="order_id", validate="one_to_one")
        g = risk_groups(d, "product_id", max(10, min_orders))
        add(
            "单商品订单体验",
            "哪些商品有可直接对应的订单评价？",
            g[["分析对象", "订单数", "有效评价订单", "低评分订单", "低评分比例", "延迟比例"]],
            "bar",
            "分析对象",
            "低评分订单",
            note="只含单一商品ID订单，即便多个相同商品明细也仅计一单；仍不能直接判定商品质量责任。",
        )
        pairs = {}
        item_categories = subset_rows(items, o)[["order_id", "category"]].drop_duplicates()
        multiple = item_categories.groupby("order_id").size()
        item_categories = item_categories[item_categories.order_id.isin(multiple[multiple.gt(1)].index)]
        for cats in item_categories.groupby("order_id").category.agg(lambda v: sorted(set(v.dropna()))):
            for pair in combinations(cats, 2):
                pairs[pair] = pairs.get(pair, 0) + 1
        basket = pd.DataFrame(
            [
                {
                    "品类组合": category_name(a) + " + " + category_name(b),
                    "共同出现订单": n,
                    "占当前订单比例": rate(n, len(o)),
                }
                for (a, b), n in pairs.items()
            ],
            columns=["品类组合", "共同出现订单", "占当前订单比例"],
        ).sort_values("共同出现订单", ascending=False)
        add(
            "跨品类购买组合",
            "哪些品类在同一订单出现？",
            basket,
            "bar",
            "品类组合",
            "共同出现订单",
            note="包含当前筛选下全部订单状态，按不同品类去重；支持度只是共现，不等于推荐增益或因果关联。",
        )
    elif module == "商家分析":
        scope = o[o.seller_count.eq(1)]
        g = risk_groups(scope, "single_seller_id", min_orders)
        add(
            "规模与体验矩阵",
            "规模大且低评分较多的商家有哪些？",
            g[["分析对象", "订单数", "有效评价订单", "低评分订单", "低评分比例", "95%下限", "95%上限", "延迟比例"]],
            "scatter",
            "有效评价订单",
            "低评分比例",
            note="只归集单商家订单；置信区间仅探索性估计，不判定责任。",
        )
        sale = seller_sales(items, o).copy()
        sale["金额排名"] = np.arange(1, len(sale) + 1)
        sale["累计金额占比"] = sale["商品金额"].cumsum() / sale["商品金额"].sum() if sale["商品金额"].sum() else np.nan
        add(
            "商家集中度",
            "商品金额有多依赖头部商家？",
            sale[["seller_id", "金额排名", "已送达订单数", "商品金额", "累计金额占比"]],
            "line",
            "金额排名",
            "累计金额占比",
            note="金额按真实明细；曲线使用全部商家，不同于按样本量筛选的体验排名。",
        )
        d = scope.copy()
        count = d.groupby("single_seller_id").order_id.transform("size")
        d["商家订单规模"] = pd.cut(
            count, [0, 30, 100, 500, np.inf], labels=["1—30单", "31—100单", "101—500单", ">500单"]
        ).astype("string")
        g = group(d, "商家订单规模", 1)
        add(
            "规模分层",
            "不同订单规模的商家体验有什么差异？",
            g[["分析对象", "订单数", "有效评价订单", "低评分比例", "取消比例", "延迟比例", "送达中位数（天）"]],
            "bar",
            "分析对象",
            "低评分比例",
            note="分层依据当前筛选窗口，不是商家全部历史规模；不可解释为规模导致体验。",
        )
        g = group(scope, "seller_state", min_orders)
        add(
            "商家地域",
            "商家所在州的履约与评价有何差异？",
            g[["分析对象", "订单数", "已送达商品金额", "有效评价订单", "低评分比例", "延迟比例", "取消比例"]],
            "bar",
            "分析对象",
            "已送达商品金额",
        )
    elif module == "地区分析":
        d = o[o.seller_count.eq(1) & o.seller_state.notna() & o.customer_state.notna()].copy()
        d["商家州"] = d.seller_state
        d["客户州"] = d.customer_state
        lanes = (
            d.groupby(["商家州", "客户州"])
            .agg(
                订单数=("order_id", "size"),
                有效履约=("is_late", "count"),
                延迟订单=("is_late", lambda v: v.fillna(False).sum()),
                送达中位数=("delivery_days", "median"),
            )
            .reset_index()
        )
        lanes["延迟比例"] = lanes["延迟订单"] / lanes["有效履约"].replace(0, np.nan)
        lanes = lanes[lanes["有效履约"].ge(min_orders)]
        add(
            "州际线路矩阵",
            "哪些起点与终点组合表现不同？",
            lanes,
            "heatmap",
            "客户州",
            "商家州",
            "延迟比例",
            note="仅展示履约有效订单达到门槛的线路；未控制商品与时间结构。",
        )
        city_scope = o.assign(客户州与城市=o.customer_state.fillna("未知") + " / " + o.customer_city.fillna("未知"))
        g = group(city_scope, "客户州与城市", min_orders)
        add(
            "城市层下钻",
            "州级指标是否掩盖城市差异？",
            g[["分析对象", "订单数", "有效评价订单", "低评分比例", "延迟比例", "送达中位数（天）"]],
            "bar",
            "分析对象",
            "订单数",
            note="按客户州与原始城市字符串联合分组，避免把不同州的同名城市合并；不推断行政地理编码。",
        )
        d = o.assign(客户州=o.customer_state)
        x = d.groupby(["order_month", "客户州"]).size().reset_index(name="订单数")
        x["月度订单占比"] = x["订单数"] / x.groupby("order_month")["订单数"].transform("sum")
        x = x.rename(columns={"order_month": "月份"})
        top = o.customer_state.value_counts().head(6).index
        x = x[x["客户州"].isin(top)]
        add(
            "地区结构变化",
            "业务是否向不同地区迁移？",
            x,
            "line",
            "月份",
            "月度订单占比",
            "客户州",
            note="仅画当前窗口订单量前6州；分母仍为各月全部地区订单，曲线之和不一定100%。",
        )
        d = band(
            o,
            "freight_share",
            [-np.inf, 0.1, 0.2, 0.3, 0.5, np.inf],
            ["≤10%", "10%—20%", "20%—30%", "30%—50%", ">50%"],
            "运费占比带",
        )
        x = (
            o.groupby("customer_state")
            .agg(
                订单数=("order_id", "size"),
                有运费订单=("freight_value", "count"),
                运费中位数=("freight_value", "median"),
                运费合计=("freight_value", "sum"),
                商品金额=("item_value", "sum"),
            )
            .reset_index()
            .rename(columns={"customer_state": "客户州"})
        )
        x["整体运费占比"] = x["运费合计"] / (x["运费合计"] + x["商品金额"]).replace(0, np.nan)
        add(
            "地区运费负担",
            "哪些地区运费占订单金额更高？",
            x[x["订单数"].ge(min_orders)],
            "bar",
            "客户州",
            "整体运费占比",
            note="有明细订单的原始运费，不是物流成本或运费利润。",
        )
    elif module == "客户与复购分析":
        c = customer_frame(o, end)
        x = (
            c.groupby("客户分层")
            .agg(
                买家数=("客户ID", "size"),
                已送达订单=("订单数", "sum"),
                商品金额=("商品金额", "sum"),
                最近性中位数=("距窗口结束天数", "median"),
            )
            .reset_index()
            if len(c)
            else pd.DataFrame()
        )
        add(
            "RFM结构",
            "近期、频次、金额对应哪些窗口内买家？",
            x,
            "bar",
            "客户分层",
            "买家数",
            note="RFM评分为窗口内相对分位，频次并列保持同分；分层规则是探索性业务切片，不是已验证流失预测。",
        )
        add(
            "多观察期复购",
            "7/30/60/90天复购有哪些差异？",
            repeat_horizons(o, end),
            "bar",
            "观察期（天）",
            "复购比例",
            note="每个观察期各自排除未成熟买家，分母不同，不能直接视为同一队列累积曲线。",
        )
        add(
            "购买队列热力图",
            "不同首购月份的后续购买活跃如何？",
            cohort_activity(o, end),
            "heatmap",
            "购买月龄",
            "首购月份（窗口内）",
            "购买活跃比例",
            note="窗口内首购、后续按日历月购买；未完整观察的月份显示为空。不是登录留存或全生命周期首购。",
        )
        d = c.sort_values("商品金额", ascending=False).copy()
        if len(d):
            d["累计买家占比"] = np.arange(1, len(d) + 1) / len(d)
            d["累计商品金额占比"] = d["商品金额"].cumsum() / d["商品金额"].sum() if d["商品金额"].sum() else np.nan
        add(
            "买家价值集中度",
            "商品金额是否集中在少数买家？",
            d[["累计买家占比", "累计商品金额占比"]] if len(d) else pd.DataFrame(),
            "line",
            "累计买家占比",
            "累计商品金额占比",
            note="历史商品金额不是预测LTV，取消及未送达订单不计入。曲线图最多均匀取500点，表与下载保留全部。",
        )
    elif module == "支付与运费分析":
        pay = subset_rows(payments, o)
        p = (
            pay.groupby("order_id")
            .agg(
                支付方式数=("payment_type", "nunique"),
                支付方式=("payment_type", "first"),
                最大分期数=("installments", "max"),
                订单支付金额=("payment_value", "sum"),
            )
            .reset_index()
        )
        p.loc[p["支付方式数"].gt(1), "支付方式"] = "混合支付"
        d = o.merge(p, on="order_id", how="left", validate="one_to_one")
        g = group(d, "支付方式", 1)
        add(
            "支付方式与体验",
            "不同支付方式的状态与体验有何差异？",
            g[["分析对象", "订单数", "有效评价订单", "低评分比例", "取消比例", "延迟比例"]],
            "bar",
            "分析对象",
            "取消比例",
            note="先按订单归并支付方式，混合支付单独一组；无因果解释。",
        )
        d["分期带"] = pd.cut(
            d["最大分期数"],
            [-1, 0, 1, 3, 6, 12, np.inf],
            labels=["0期记录", "1期", "2—3期", "4—6期", "7—12期", ">12期"],
        ).astype("string")
        g = group(d, "分期带", 1)
        add(
            "分期与订单金额",
            "分期结构和订单规模是否相关？",
            g[["分析对象", "订单数", "已送达商品金额", "有效评价订单", "低评分比例", "取消比例"]],
            "bar",
            "分析对象",
            "订单数",
            note="多支付订单取最大分期数；0期保留原始编码，不自动解释为现金。",
        )
        x = (
            pay.merge(o[["order_id", "order_status"]], on="order_id", validate="many_to_one")
            .groupby("order_status")
            .agg(
                支付记录数=("order_id", "size"), 涉及订单=("order_id", "nunique"), 支付记录金额=("payment_value", "sum")
            )
            .reset_index()
        )
        x["状态"] = x.order_status.map(STATUS)
        add(
            "支付金额边界",
            "支付记录金额中有哪些订单状态？",
            x[["状态", "涉及订单", "支付记录数", "支付记录金额"]],
            "bar",
            "状态",
            "支付记录金额",
            note="取消订单有支付记录不等于未退款；源数据没有完整退款流水。",
        )
        d = o[o.freight_share.notna()].copy()
        d["运费占比带"] = pd.cut(
            d.freight_share,
            [-np.inf, 0.1, 0.2, 0.3, 0.5, np.inf],
            labels=["≤10%", "10%—20%", "20%—30%", "30%—50%", ">50%"],
        ).astype("string")
        g = group(d, "运费占比带", 1)
        add(
            "运费与状态联查",
            "高运费占比群体是否同时有更多取消或低评分？",
            g[["分析对象", "订单数", "有效评价订单", "低评分比例", "取消比例", "延迟比例"]],
            "bar",
            "分析对象",
            "低评分比例",
            note="运费负担与商品重量、地区和价格有关，不能单独归因为运费导致。",
        )
    else:
        d = o.copy()
        d["低评分"] = d.low_score.fillna(False)
        d["延迟送达"] = d.is_late.fillna(False)
        d["取消"] = d.order_status.eq("canceled")
        d["不可供货"] = d.order_status.eq("unavailable")
        flags = ["低评分", "延迟送达", "取消", "不可供货"]
        records = []
        for a in flags:
            for b in flags:
                records.append({"信号A": a, "信号B": b, "共同订单": int((d[a] & d[b]).sum())})
        add(
            "问题重叠",
            "多个信号是否来自同一批订单？",
            pd.DataFrame(records),
            "heatmap",
            "信号A",
            "信号B",
            "共同订单",
            note=f"至少一个信号的去重订单共{int(d[flags].any(axis=1).sum()):,}单；对角线为各信号总数，不可把矩阵相加作为损失。未评价/无法判断延迟者不计入对应信号。",
        )
        g = risk_groups(o[o.category_count.eq(1)], "single_category", min_orders)
        g["分析对象"] = g["分析对象"].map(category_name)
        add(
            "品类问题贡献",
            "规模和异常比例一起看，优先核查哪些品类？",
            g[["分析对象", "有效评价订单", "低评分订单", "低评分比例", "低评分贡献占比", "较同口径总体差（百分点）"]],
            "bar",
            "分析对象",
            "低评分订单",
            note="按低评分订单数排序用于安排核查，不是可挽回订单或因果影响估计。",
        )
        add(
            "月份变化检查",
            "哪些月份出现可比指标变化？",
            complete_month_changes(o, start, end, min_orders),
            "line",
            "月份",
            "低评分变化（百分点）",
            note="仅对相邻完整月、达标分母计算变化；不是自动显著性检验。",
        )
        checks = []
        for name, valid in [
            ("有效评价", o.valid_review.fillna(False)),
            ("评价正文", o.valid_review.fillna(False) & o.has_text.fillna(False)),
            ("可判断延迟", o.is_late.notna()),
            ("单一品类", o.category_count.eq(1)),
            ("单一商家", o.seller_count.eq(1)),
        ]:
            checks.append(
                {
                    "证据条件": name,
                    "可用订单": int(valid.sum()),
                    "当前订单": len(o),
                    "覆盖率": rate(valid.sum(), len(o)),
                }
            )
        add(
            "证据覆盖与行动",
            "哪些结论仍缺少足够证据？",
            pd.DataFrame(checks),
            "bar",
            "证据条件",
            "覆盖率",
            note="处理路径：确定对象 → 核查订单和原文 → 记录假设 → 回到对应模块分层验证。评论语义分类仍待接入模型。",
        )
    return result

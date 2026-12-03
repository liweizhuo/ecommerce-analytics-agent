"""Pure analytics for the local Olist dashboard. Rates always expose denominators."""

import duckdb
import numpy as np
import pandas as pd
from project_paths import DATA_ROOT
from project_paths import ROOT as ROOT

MODULES = [
    "经营总览",
    "订单状态分析",
    "履约分析",
    "客户反馈分析",
    "商品与品类分析",
    "商家分析",
    "地区分析",
    "客户与复购分析",
    "支付与运费分析",
    "综合诊断",
]
STATUS = {
    "delivered": "已送达",
    "canceled": "已取消",
    "unavailable": "不可供货",
    "shipped": "运输中",
    "invoiced": "已开票",
    "processing": "处理中",
    "created": "已创建",
    "approved": "已审批",
}
CATEGORIES = {
    "fashion_male_clothing": "时尚男装",
    "bed_bath_table": "床品与家居织物",
    "health_beauty": "健康美容",
    "sports_leisure": "运动休闲",
    "computers_accessories": "电脑及配件",
    "furniture_decor": "家具装饰",
    "housewares": "家居用品",
    "watches_gifts": "手表礼品",
    "telephony": "电话通信",
    "garden_tools": "园艺工具",
    "auto": "汽车用品",
    "toys": "玩具",
    "cool_stuff": "创意商品",
    "perfumery": "香水香氛",
    "baby": "母婴用品",
    "electronics": "电子产品",
    "stationery": "文具",
    "fashion_bags_accessories": "箱包配饰",
    "pet_shop": "宠物用品",
    "office_furniture": "办公家具",
    "consoles_games": "游戏主机与游戏",
    "luggage_accessories": "行李箱配件",
    "construction_tools_construction": "建筑工具",
    "home_construction": "家装建材",
    "musical_instruments": "乐器",
    "small_appliances": "小家电",
    "food": "食品",
    "books_general_interest": "综合图书",
    "unknown": "未知品类",
}


def category_name(v):
    return CATEGORIES.get(v, v)


def rate(n, d):
    return float(n / d) if d else np.nan


def load_data(path=None):
    """读取本地订单事实、商品明细和支付记录。三表粒度不同，关联前必须明确是否先按 order_id 聚合。"""
    path = path or DATA_ROOT / "database/olist.duckdb"
    with duckdb.connect(str(path), read_only=True) as c:
        orders = c.execute("""SELECT f.*,cu.customer_city,s.seller_state,s.seller_city,
   CASE WHEN approved_at>=purchased_at THEN date_diff('second',purchased_at,approved_at)/86400.0 END approval_days,
   CASE WHEN carrier_at>=approved_at THEN date_diff('second',approved_at,carrier_at)/86400.0 END approval_to_carrier_days
   FROM fact_order f LEFT JOIN raw_customers cu USING(customer_id)
   LEFT JOIN raw_sellers s ON f.single_seller_id=s.seller_id""").df()
        items = c.execute("""SELECT i.order_id,i.order_item_id,i.product_id,i.seller_id,
   cast(i.price AS DOUBLE) price,cast(i.freight_value AS DOUBLE) freight_value,
   try_cast(i.shipping_limit_date AS TIMESTAMP) shipping_limit_at,
   p.category,try_cast(p.product_weight_g AS DOUBLE) product_weight_g,
   try_cast(p.product_length_cm AS DOUBLE) product_length_cm,
   try_cast(p.product_height_cm AS DOUBLE) product_height_cm,
   try_cast(p.product_width_cm AS DOUBLE) product_width_cm
   FROM raw_items i LEFT JOIN dim_product p USING(product_id)""").df()
        payments = c.execute("""SELECT order_id,payment_sequential,payment_type,
   try_cast(payment_installments AS INTEGER) installments,
   cast(payment_value AS DOUBLE) payment_value FROM raw_payments""").df()
    for col in ["valid_review", "low_score", "is_late", "has_text"]:
        orders[col] = orders[col].astype("boolean")
    orders["order_month"] = orders.purchased_at.dt.to_period("M").astype(str)
    orders["category_label"] = orders.single_category.map(category_name)
    orders["status_label"] = orders.order_status.map(STATUS).fillna(orders.order_status)
    orders["freight_share"] = orders.freight_value / (orders.item_value + orders.freight_value).replace(0, np.nan)
    return orders, items, payments


def select_orders(orders, start, end, state="全部", category="全部"):
    """按下单日期（含首尾）、客户州与单一品类筛选；返回副本，避免并发请求修改缓存事实表。"""
    mask = orders.purchased_at.ge(pd.Timestamp(start)) & orders.purchased_at.lt(
        pd.Timestamp(end) + pd.Timedelta(days=1)
    )
    if state != "全部":
        mask &= orders.customer_state.eq(state)
    if category != "全部":
        mask &= orders.single_category.eq(category) & orders.category_count.eq(1)
    return orders.loc[mask].copy()


def subset_rows(frame, orders):
    return frame[frame.order_id.isin(orders.order_id)].copy()


def summary(o):
    """计算基础指标。订单计全部状态；商品金额计已送达；评分率与延迟率使用各自有效分母。"""
    valid = o.valid_review.fillna(False)
    low = o.low_score.fillna(False)
    eligible = o.is_late.notna()
    delivered = o.order_status.eq("delivered")
    cancel = o.order_status.eq("canceled")
    unavailable = o.order_status.eq("unavailable")
    return {
        "orders": len(o),
        "delivered_orders": int(delivered.sum()),
        "delivered_item_value": float(o.loc[delivered, "item_value"].sum()),
        "item_value_orders": int(o.loc[delivered, "item_value"].notna().sum()),
        "rated_orders": int(valid.sum()),
        "low_orders": int(low.sum()),
        "low_rate": rate(low.sum(), valid.sum()),
        "review_coverage": rate(valid.sum(), len(o)),
        "late_eligible": int(eligible.sum()),
        "late_orders": int(o.is_late.fillna(False).sum()),
        "late_rate": rate(o.is_late.fillna(False).sum(), eligible.sum()),
        "canceled_orders": int(cancel.sum()),
        "cancel_rate": rate(cancel.sum(), len(o)),
        "unavailable_orders": int(unavailable.sum()),
        "unavailable_rate": rate(unavailable.sum(), len(o)),
        "text_orders": int((valid & o.has_text.fillna(False)).sum()),
        "customers": int(o.customer_unique_id.nunique()),
        "median_delivery_days": float(o.delivery_days.median()) if o.delivery_days.notna().any() else np.nan,
    }


def monthly(o):
    rec = []
    for month, g in o.groupby("order_month", sort=True):
        s = summary(g)
        s["month"] = month
        rec.append(s)
    return pd.DataFrame(rec)


def grouped(o, key, min_orders=1):
    if o.empty:
        return pd.DataFrame(columns=["group", *summary(o).keys()])
    delivered = o.order_status.eq("delivered")
    x = pd.DataFrame(
        {
            "group": o[key].astype("string").fillna("未知"),
            "order_id": o.order_id,
            "customer": o.customer_unique_id,
            "delivered": delivered.astype(int),
            "amount": o.item_value.where(delivered, 0),
            "amount_known": (delivered & o.item_value.notna()).astype(int),
            "valid": o.valid_review.fillna(False).astype(int),
            "low": o.low_score.fillna(False).astype(int),
            "eligible": o.is_late.notna().astype(int),
            "late": o.is_late.fillna(False).astype(int),
            "canceled": o.order_status.eq("canceled").astype(int),
            "unavailable": o.order_status.eq("unavailable").astype(int),
            "text": (o.valid_review.fillna(False) & o.has_text.fillna(False)).astype(int),
            "delivery_days": o.delivery_days,
        }
    )
    g = (
        x.groupby("group", dropna=False)
        .agg(
            orders=("order_id", "size"),
            customers=("customer", "nunique"),
            delivered_orders=("delivered", "sum"),
            delivered_item_value=("amount", "sum"),
            item_value_orders=("amount_known", "sum"),
            rated_orders=("valid", "sum"),
            low_orders=("low", "sum"),
            late_eligible=("eligible", "sum"),
            late_orders=("late", "sum"),
            canceled_orders=("canceled", "sum"),
            unavailable_orders=("unavailable", "sum"),
            text_orders=("text", "sum"),
            median_delivery_days=("delivery_days", "median"),
        )
        .reset_index()
    )
    for target, num, den in [
        ("low_rate", "low_orders", "rated_orders"),
        ("late_rate", "late_orders", "late_eligible"),
        ("cancel_rate", "canceled_orders", "orders"),
        ("unavailable_rate", "unavailable_orders", "orders"),
        ("review_coverage", "rated_orders", "orders"),
    ]:
        g[target] = g[num] / g[den].replace(0, np.nan)
    return g[g.orders.ge(min_orders)].sort_values(["low_orders", "orders"], ascending=False)


def delivery_stages(o):
    rec = []
    for col, label in [
        ("approval_days", "下单 → 付款审批"),
        ("approval_to_carrier_days", "审批 → 交承运商"),
        ("transit_days", "交承运商 → 送达"),
        ("delivery_days", "下单 → 送达"),
    ]:
        values = o.loc[o.order_status.eq("delivered"), col].dropna()
        rec.append(
            {
                "阶段": label,
                "有效订单": len(values),
                "中位数（天）": values.median(),
                "P90（天）": values.quantile(0.9) if len(values) else np.nan,
            }
        )
    return pd.DataFrame(rec)


def review_delivery(o):
    pop = o[o.valid_review.fillna(False) & o.is_late.notna()]
    rec = []
    for flag, label in [(False, "准时送达"), (True, "延迟送达")]:
        g = pop[pop.is_late.eq(flag)]
        n = len(g)
        low = int(g.low_score.fillna(False).sum())
        rec.append({"配送分组": label, "有效评价订单": n, "低评分订单": low, "低评分比例": rate(low, n)})
    return pd.DataFrame(rec)


def category_sales(items, o):
    x = subset_rows(items, o)
    x = x.merge(o[["order_id", "order_status"]], on="order_id", validate="many_to_one")
    x = x[x.order_status.eq("delivered")]
    if x.empty:
        return pd.DataFrame(columns=["category", "订单数", "明细项数", "商品金额", "运费"])
    return (
        x.groupby("category", dropna=False)
        .agg(
            订单数=("order_id", "nunique"),
            明细项数=("order_item_id", "size"),
            商品金额=("price", "sum"),
            运费=("freight_value", "sum"),
        )
        .reset_index()
        .sort_values("商品金额", ascending=False)
    )


def product_sales(items, o):
    x = subset_rows(items, o).merge(o[["order_id", "order_status"]], on="order_id", validate="many_to_one")
    x = x[x.order_status.eq("delivered")]
    return (
        x.groupby(["product_id", "category"], dropna=False)
        .agg(订单数=("order_id", "nunique"), 明细项数=("order_item_id", "size"), 商品金额=("price", "sum"))
        .reset_index()
        .sort_values("商品金额", ascending=False)
    )


def seller_sales(items, o):
    x = subset_rows(items, o).merge(o[["order_id", "order_status"]], on="order_id", validate="many_to_one")
    x = x[x.order_status.eq("delivered")]
    return (
        x.groupby("seller_id")
        .agg(已送达订单数=("order_id", "nunique"), 商品金额=("price", "sum"), 运费=("freight_value", "sum"))
        .reset_index()
        .sort_values("商品金额", ascending=False)
    )


def payment_stats(payments, o):
    p = subset_rows(payments, o)
    if p.empty:
        return pd.DataFrame(columns=["payment_type", "支付记录数", "涉及订单", "支付金额", "金额占比"])
    a = (
        p.groupby("payment_type")
        .agg(支付记录数=("order_id", "size"), 涉及订单=("order_id", "nunique"), 支付金额=("payment_value", "sum"))
        .reset_index()
    )
    a["金额占比"] = a["支付金额"] / a["支付金额"].sum() if a["支付金额"].sum() else np.nan
    return a.sort_values("支付金额", ascending=False)


def repeat_customers(o, end):
    p = o[o.order_status.eq("delivered")].sort_values("purchased_at")
    if p.empty:
        return {
            "buyers": 0,
            "repeat_buyers": 0,
            "repeat_rate": np.nan,
            "mature_buyers": 0,
            "repeat_30": 0,
            "repeat_30_rate": np.nan,
        }, pd.DataFrame()
    groups = p.groupby("customer_unique_id").agg(
        first=("purchased_at", "min"),
        last=("purchased_at", "max"),
        orders=("order_id", "nunique"),
        amount=("item_value", "sum"),
    )
    groups["cohort"] = groups["first"].dt.to_period("M").astype(str)
    cutoff = pd.Timestamp(end) + pd.Timedelta(days=1)
    mature = groups["first"].le(cutoff - pd.Timedelta(days=30))
    events = p[["customer_unique_id", "order_id", "purchased_at"]].merge(
        groups[["first"]], left_on="customer_unique_id", right_index=True, validate="many_to_one"
    )
    # Distinct later timestamp; same-timestamp split orders do not count as a later 30-day repeat.
    repeat_ids = set(
        events.loc[
            events.purchased_at.gt(events["first"]) & events.purchased_at.le(events["first"] + pd.Timedelta(days=30)),
            "customer_unique_id",
        ]
    )
    groups["repeat_30"] = groups.index.isin(repeat_ids)
    rec = []
    for month, g in groups.groupby("cohort"):
        gm = g[g["first"].le(cutoff - pd.Timedelta(days=30))]
        rec.append(
            {
                "首购月份（窗口内）": month,
                "买家数": len(g),
                "成熟买家数": len(gm),
                "30天复购买家": int(gm.repeat_30.sum()),
                "30天复购率": rate(gm.repeat_30.sum(), len(gm)),
            }
        )
    return {
        "buyers": len(groups),
        "repeat_buyers": int(groups.orders.ge(2).sum()),
        "repeat_rate": rate(groups.orders.ge(2).sum(), len(groups)),
        "mature_buyers": int(mature.sum()),
        "repeat_30": int(groups.loc[mature, "repeat_30"].sum()),
        "repeat_30_rate": rate(groups.loc[mature, "repeat_30"].sum(), mature.sum()),
    }, pd.DataFrame(rec)


def diagnostics(o, min_orders=100):
    s = summary(o)
    out = []

    def add(domain, signal, numerator, denominator, value, action):
        out.append(
            {
                "分析方向": domain,
                "检查信号": signal,
                "涉及订单": int(numerator),
                "分母订单": int(denominator),
                "比例": value,
                "下一步核查": action,
            }
        )

    add(
        "订单状态",
        "取消订单",
        s["canceled_orders"],
        s["orders"],
        s["cancel_rate"],
        "按品类、月份、地区拆分；数据没有取消原因，不能推断责任。",
    )
    add(
        "订单状态",
        "不可供货订单",
        s["unavailable_orders"],
        s["orders"],
        s["unavailable_rate"],
        "定位相关商品和商家；无库存流水，不能认定库存不足。",
    )
    add(
        "客户反馈",
        "低评分订单",
        s["low_orders"],
        s["rated_orders"],
        s["low_rate"],
        "检索原文，区分配送、商品、包装等可能诉求。",
    )
    add(
        "履约",
        "延迟送达订单",
        s["late_orders"],
        s["late_eligible"],
        s["late_rate"],
        "拆分审批、发运、运输阶段，再对比地区与商家。",
    )
    for key, domain, scope in [
        ("single_category", "品类", o[o.category_count.eq(1) & o.single_category.ne("unknown")]),
        ("single_seller_id", "商家", o[o.seller_count.eq(1)]),
        ("customer_state", "地区", o),
    ]:
        g = grouped(scope, key, min_orders)
        if g.empty:
            continue
        g = (
            g[g.rated_orders.ge(min_orders) & g.low_rate.gt(summary(scope)["low_rate"])]
            .sort_values("low_orders", ascending=False)
            .head(3)
        )
        for _, r in g.iterrows():
            name = category_name(r["group"]) if key == "single_category" else r["group"]
            add(
                domain,
                f"{name}：低评分比例高于同口径总体",
                r.low_orders,
                r.rated_orders,
                r.low_rate,
                "这是描述性筛查，需核查样本结构和原文，不是因果排名。",
            )
    return pd.DataFrame(out)


def observations(module, o, items, payments, min_orders, end):
    s = summary(o)
    notes = []

    def pct(x):
        return "不可计算" if pd.isna(x) else f"{x:.2%}"

    if module == "经营总览":
        notes = [
            f"当前窗口共{s['orders']:,}单，已送达{s['delivered_orders']:,}单；已送达商品金额R$ {s['delivered_item_value']:,.2f}。",
            f"有效评价覆盖率{pct(s['review_coverage'])}；体验指标仅反映有评价或可判断履约的群体。",
        ]
    elif module == "订单状态分析":
        notes = [
            f"取消{s['canceled_orders']:,}单（{pct(s['cancel_rate'])}），不可供货{s['unavailable_orders']:,}单（{pct(s['unavailable_rate'])}）。"
        ]
        g = grouped(o, "customer_state", min_orders)
        if len(g):
            r = g.sort_values("canceled_orders", ascending=False).iloc[0]
            notes.append(
                f"符合规模筛选的客户州中，{r['group']}取消订单最多：{r.canceled_orders:,}单；需结合订单规模与取消比例核查。"
            )
    elif module == "履约分析":
        stages = delivery_stages(o)
        stage = stages[stages["阶段"].ne("下单 → 送达")].dropna(subset=["中位数（天）"])
        notes = [f"{s['late_eligible']:,}单可以判断是否延迟，其中{s['late_orders']:,}单延迟（{pct(s['late_rate'])}）。"]
        if len(stage):
            r = stage.sort_values("中位数（天）", ascending=False).iloc[0]
            notes.append(
                f"分阶段中位数最长的是“{r['阶段']}”：{r['中位数（天）']:.1f}天；需进一步分地区、商家和品类检查。"
            )
    elif module == "客户反馈分析":
        notes = [
            f"有效评价{s['rated_orders']:,}单，其中低评分{s['low_orders']:,}单（{pct(s['low_rate'])}）；可检索正文{s['text_orders']:,}条。",
            "当前还不能判定质量、包装、服务等诉求占比，需要原文语义标注与评测。",
        ]
    elif module == "商品与品类分析":
        sales = category_sales(items, o)
        if len(sales):
            r = sales.iloc[0]
            notes = [
                f"已送达商品金额最高的品类是{category_name(r['category'])}：R$ {r['商品金额']:,.2f}，涉及{r['订单数']:,}单。",
                "销售规模与体验需分开看：金额按明细归属，评分仅在单一品类订单中比较。",
            ]
    elif module == "商家分析":
        sales = seller_sales(items, o)
        if len(sales):
            top = sales.head(10)["商品金额"].sum() / sales["商品金额"].sum() if sales["商品金额"].sum() else np.nan
            notes = [
                f"已送达商品金额前10位商家合计占{pct(top)}，可作为商家集中度观察。",
                f"单商家订单{o.seller_count.eq(1).sum():,}单，多商家订单{o.seller_count.gt(1).sum():,}单；后者不做整单评价归责。",
            ]
    elif module == "地区分析":
        g = grouped(o, "customer_state", min_orders)
        if len(g):
            r = g.sort_values("orders", ascending=False).iloc[0]
            notes = [
                f"符合规模筛选的客户州中，{r['group']}订单最多：{r.orders:,}单，占当前订单{pct(r.orders / len(o))}。",
                "地区差异同时受商品、商家和月份结构影响，先比较规模，再检查比例与证据。",
            ]
    elif module == "客户与复购分析":
        rs, _ = repeat_customers(o, end)
        notes = [
            f"窗口内已送达买家{rs['buyers']:,}位，其中{rs['repeat_buyers']:,}位有至少2单（{pct(rs['repeat_rate'])}）。",
            f"完整30天观察期买家{rs['mature_buyers']:,}位，其中{rs['repeat_30']:,}位发生后续30天购买（{pct(rs['repeat_30_rate'])}）；不是生命周期留存。",
        ]
    elif module == "支付与运费分析":
        p = payment_stats(payments, o)
        if len(p):
            r = p.iloc[0]
            notes = [
                f"支付记录金额最高的方式为{r['payment_type']}，占支付记录金额{pct(r['金额占比'])}。",
                "同一订单可能多种支付方式；支付金额包含当前范围内取消订单，不能等同净收入。",
            ]
    else:
        notes = [
            "同时检查状态、反馈、履约、品类、商家与地区，不按单一指标预设原因。",
            "筛查信号进入订单原文核查，再区分事实、可能解释与行动；目前不使用大模型生成结论。",
        ]
    return notes

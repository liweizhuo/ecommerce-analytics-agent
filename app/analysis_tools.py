"""Deterministic standard-analysis tools; model planning lives in unified_agent."""

import json
from datetime import date

import numpy as np
import pandas as pd
from analytics import (
    CATEGORIES,
    category_name,
    delivery_stages,
    diagnostics,
    grouped,
    monthly,
    payment_stats,
    repeat_customers,
    select_orders,
    summary,
)
from deep_analytics import deep_sections
from llm_runtime import (
    ROOT,
)

TOPICS = json.loads((ROOT / "configs/ai_topics.json").read_text(encoding="utf-8"))
PROMPT_VERSION = "olist-budget-v2"
# Deterministic input contract; model tool descriptions are owned by MCP.
ALLOWED_FIELDS = ("intent", "topic", "group", "metric", "start", "end", "state", "category", "limit", "message")
ALLOWED_INTENTS = (
    "summary",
    "ranking",
    "trend",
    "status",
    "delivery",
    "ratings",
    "payment",
    "repeat",
    "diagnostic",
    "topic",
    "clarify",
    "unsupported",
)
ALLOWED_METRICS = {
    "orders",
    "low_rate",
    "low_orders",
    "late_rate",
    "late_orders",
    "cancel_rate",
    "canceled_orders",
    "delivered_item_value",
}


class ToolError(ValueError):
    pass


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, list):
        return [clean(v) for v in value]
    if isinstance(value, (np.integer, np.floating)):
        value = value.item()
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return None
    if isinstance(value, (pd.Timestamp, date)):
        return value.isoformat()
    if isinstance(value, float):
        return round(value, 6)
    return value


def execute_tool(params, full, items, payments, scope):
    allowed = set(ALLOWED_FIELDS)
    if not isinstance(params, dict) or set(params) - allowed:
        raise ToolError("工具参数包含未知字段。")
    if params.get("intent") == "repeat" and params.get("topic") == "多观察期复购":
        params = dict(params, intent="topic")
    intent = params.get("intent")
    valid = ALLOWED_INTENTS
    if intent not in valid:
        raise ToolError("不支持的分析任务。")
    if intent in ["clarify", "unsupported"]:
        return {
            "kind": intent,
            "message": str(params.get("message") or "请明确分析时间、指标和对象。")[:300],
            "rows": [],
        }
    try:
        base_start = date.fromisoformat(str(scope["start"]))
        base_end = date.fromisoformat(str(scope["end"]))
        start = date.fromisoformat(params.get("start") or str(base_start))
        end = date.fromisoformat(params.get("end") or str(base_end))
    except (TypeError, ValueError):
        raise ToolError("日期必须为YYYY-MM-DD。") from None
    if start < base_start or end > base_end or start > end:
        raise ToolError("问题日期超出当前筛选范围，请先调整顶部筛选。")
    state = params.get("state") or scope["state"]
    category = params.get("category") or scope["category"]
    if state not in ["全部", *full.customer_state.dropna().unique().tolist()]:
        raise ToolError("无法识别客户州，请使用如SP、RJ的州代码。")
    reverse = {v: k for k, v in CATEGORIES.items()}
    category = reverse.get(category, category)
    if category not in ["全部", *full.single_category.dropna().unique().tolist()]:
        raise ToolError("无法识别品类，请使用页面提供的品类名称。")
    if scope["state"] != "全部" and state != scope["state"]:
        raise ToolError("问题客户州与当前筛选冲突，请先调整顶部筛选。")
    if scope["category"] != "全部" and category != scope["category"]:
        raise ToolError("问题品类与当前筛选冲突，请先调整顶部筛选。")
    n = scope["min_orders"]
    limit = params.get("limit", 5)
    if type(limit) is not int or not 1 <= limit <= 10:
        raise ToolError("排名条数必须在1—10之间。")
    o = select_orders(full, start, end, state, category)
    actual_scope = {"start": str(start), "end": str(end), "state": state, "category": category, "min_orders": n}
    if o.empty:
        return {"kind": "empty", "message": "当前问题条件下没有订单。", "scope": actual_scope, "rows": []}
    note = "数据为历史最终结果；关联不代表因果。"
    if intent == "topic":
        title = params.get("topic")
        if title not in TOPICS:
            raise ToolError("请指定受支持的专题分析名称。")
        part = next(p for p in deep_sections(TOPICS[title], o, items, payments, start, end, n) if p["title"] == title)
        return clean(
            {
                "kind": "data",
                "intent": intent,
                "topic": title,
                "module": TOPICS[title],
                "scope": actual_scope,
                "population_orders": len(o),
                "rows": part["table"].to_dict("records"),
                "note": note + part["note"],
                "question": part["question"],
            }
        )
    elif intent == "summary":
        s = summary(o)
        df = pd.DataFrame(
            [
                {
                    "orders": s["orders"],
                    "delivered_orders": s["delivered_orders"],
                    "delivered_item_value": s["delivered_item_value"],
                    "rated_orders": s["rated_orders"],
                    "low_orders": s["low_orders"],
                    "low_rate": s["low_rate"],
                    "late_eligible": s["late_eligible"],
                    "late_orders": s["late_orders"],
                    "late_rate": s["late_rate"],
                }
            ]
        )
    elif intent == "ranking":
        field = {
            "category": "single_category",
            "seller": "single_seller_id",
            "state": "customer_state",
            "city": "customer_city",
            "customer": "customer_unique_id",
        }.get(params.get("group", "category"))
        if not field:
            raise ToolError("不支持的分组维度。")
        population = o
        if field == "single_category":
            population = o[o.category_count.eq(1) & o.single_category.ne("unknown")]
            note += "品类排名仅单一已知品类订单。"
        if field == "single_seller_id":
            population = o[o.seller_count.eq(1)]
            note += "商家排名仅单商家订单。"
        if field == "customer_city":
            population = o.assign(city_key=o.customer_state.fillna("未知") + " / " + o.customer_city.fillna("未知"))
            field = "city_key"
        metric = params.get("metric", "low_orders")
        if metric not in ALLOWED_METRICS:
            raise ToolError("不支持的排名指标。")
        customer_group = field == "customer_unique_id"
        effective_n = 1 if customer_group and not metric.endswith("_rate") else n
        if customer_group:
            population = population[population.customer_unique_id.notna()]
            note += "按匿名跨订单客户ID去重分组，不含姓名或联系方式；数量和金额排名采用至少1单，比例排名仍使用顶部样本门槛，避免小样本误判。"
        g = grouped(population, field, effective_n)
        if metric == "low_rate":
            g = g[g.rated_orders.ge(n)]
        if metric == "late_rate":
            g = g[g.late_eligible.ge(n)]
        if field == "single_category":
            g["group"] = g["group"].map(category_name)
        columns = list(
            dict.fromkeys(
                [
                    "group",
                    metric,
                    "orders",
                    "rated_orders",
                    "low_orders",
                    "low_rate",
                    "late_eligible",
                    "late_orders",
                    "late_rate",
                ]
            )
        )
        df = g.sort_values(
            ([metric, "orders", "group"] if metric != "orders" else ["orders", "group"]),
            ascending=([False, False, True] if metric != "orders" else [False, True]),
        ).head(limit)[columns]
        note += f"订单样本至少{effective_n}，比例排名对应分母也至少{n}；降序展示前{limit}组。金额为已送达商品明细金额。"
    elif intent == "trend":
        df = monthly(o)[
            [
                "month",
                "orders",
                "delivered_item_value",
                "rated_orders",
                "low_orders",
                "low_rate",
                "late_eligible",
                "late_orders",
                "late_rate",
            ]
        ]
        df.loc[df.rated_orders.lt(n), "low_rate"] = np.nan
        df.loc[df.late_eligible.lt(n), "late_rate"] = np.nan
        note += "按购买月份，不完整月份不计算环比；比例分母不足门槛显示为空。"
    elif intent == "status":
        df = o.groupby("status_label").size().reset_index(name="orders")
        df["share"] = df.orders / len(o)
        note += "状态组成不是转化漏斗，缺少取消原因。"
    elif intent == "delivery":
        df = delivery_stages(o)
        note += "各阶段分母不同，中位数不可相加；发运前耗时不等于仓库纯处理。"
    elif intent == "ratings":
        df = o[o.valid_review.fillna(False)].groupby("review_score").size().reset_index(name="rated_orders")
        df["share"] = df.rated_orders / df.rated_orders.sum()
        note += "每单最新有效评价，未评价不代表满意；未完成主题标注。"
    elif intent == "payment":
        df = payment_stats(payments, o)
        note += "支付记录金额含取消订单，不是退款后净收款；一单可多种支付。"
    elif intent == "repeat":
        repeat, df = repeat_customers(o, end)
        df = df.rename(
            columns={
                "首购月份（窗口内）": "month",
                "买家数": "buyers",
                "成熟买家数": "mature_buyers",
                "30天复购买家": "repeat_buyers_30",
                "30天复购率": "repeat_rate_30",
            }
        )
        note += "窗口内首次已送达购买；30天指标排除未成熟买家；不是生命周期复购或登录留存。"
    else:
        df = diagnostics(o, n)
        note += "不同信号可涉及同一订单，不可相加；优先级仅安排核查，不是因果或损失判断。"
    return clean(
        {
            "kind": "data",
            "intent": intent,
            "scope": actual_scope,
            "population_orders": len(o),
            "rows": df.to_dict("records"),
            "note": note,
        }
    )

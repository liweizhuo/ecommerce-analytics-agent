"""Scoped data tools; SELECT-only SQL executes on isolated in-memory copies."""

import threading
from datetime import date
from functools import lru_cache

import duckdb
import sqlglot
from analysis_tools import clean, execute_tool
from analytics import CATEGORIES, load_data, select_orders
from execution_limits import current_limits
from sqlglot import exp


@lru_cache(maxsize=1)
def source():
    return load_data()


def validate_scope(scope):
    full, _, _ = source()
    s = dict(scope)
    if set(s) != {"start", "end", "state", "category", "min_orders"}:
        raise ValueError("范围字段不完整或包含未知字段。")
    a = date.fromisoformat(s["start"])
    b = date.fromisoformat(s["end"])
    if a > b or a < full.purchased_at.min().date() or b > full.purchased_at.max().date():
        raise ValueError("日期必须在2016—2018数据范围内且开始不晚于结束。")
    s["category"] = {v: k for k, v in CATEGORIES.items()}.get(s["category"], s["category"])
    if s["category"] not in ["全部", *full.single_category.dropna().unique()]:
        raise ValueError("未知品类。")
    if s["state"] not in ["全部", *full.customer_state.dropna().unique()]:
        raise ValueError("未知客户州。")
    if type(s["min_orders"]) is not int or s["min_orders"] < 1:
        raise ValueError("样本门槛必须为正整数。")
    return s


def frames(scope, seller_id=""):
    """在同一订单集合上切出订单、商品和支付数据；指定商家时仅使用单商家订单归属。"""
    scope = validate_scope(scope)
    o, i, p = source()
    o = select_orders(o, scope["start"], scope["end"], scope["state"], scope["category"])
    if seller_id:
        o = o[o.seller_count.eq(1) & o.single_seller_id.eq(seller_id)]
    ids = set(o.order_id)
    return scope, o, i[i.order_id.isin(ids)], p[p.order_id.isin(ids)]


def business_context(scope):
    """向模型提供真实字段与口径，不能把这份说明当成已经查询过的经营事实。"""
    scope = validate_scope(scope)
    return {
        "scope": scope,
        "definitions": {
            "low_score": "每订单最新有效评价1—2星",
            "low_rate": "低评分订单数/有效1—5星评价订单数",
            "late_rate": "延迟订单/可判断延迟的已送达订单",
            "amount": "已送达商品明细金额BRL，不是利润",
            "seller": "商家评价仅单商家订单；category筛选仅单品类订单",
            "min_orders": "只限制排名/分组展示，不用于按商家过滤总体订单；summary包括范围内所有订单",
        },
        "sql_tables": {
            "orders": [
                "order_id",
                "customer_unique_id",
                "customer_state",
                "customer_city",
                "purchased_at",
                "order_status",
                "single_category",
                "category_count",
                "single_seller_id",
                "seller_count",
                "item_value",
                "review_score",
                "valid_review",
                "low_score",
                "is_late",
                "delivery_days",
                "approved_at",
                "carrier_at",
                "delivered_at",
                "estimated_at",
                "review_created_at",
                "review_answered_at",
            ],
            "items": [
                "order_id",
                "product_id",
                "seller_id",
                "category",
                "price",
                "freight_value",
                "shipping_limit_at",
                "product_weight_g",
                "product_length_cm",
                "product_height_cm",
                "product_width_cm",
            ],
            "payments": ["order_id", "payment_type", "installments", "payment_value"],
        },
        "categories": CATEGORIES,
        "limits": f"SQL仅SELECT，最多{current_limits().sql_rows}行，{current_limits().sql_timeout_seconds}秒。关联items/payments前先按order_id聚合，避免金额放大。",
    }


def analyze(scope, kind="summary", group="category", metric="orders", limit=5, seller_id="", start="", end=""):
    """标准指标查询入口。start/end 会实际改变筛选范围，不只改回答中的日期标签。"""
    scope = dict(scope)
    if start:
        scope["start"] = start
    if end:
        scope["end"] = end
    s, o, i, p = frames(scope, seller_id)
    if o.empty:
        return {"kind": "empty", "scope": s, "seller_id": seller_id, "rows": [], "message": "当前条件没有订单。"}
    params = {"intent": kind}
    if kind == "ranking":
        params.update(group=group, metric=metric, limit=limit)
    result = execute_tool(params, o, i, p, s)
    result["seller_id"] = seller_id
    if kind == "ranking":
        result["group_by"] = group
    if kind == "summary":
        result["note"] += "总体统计不按商家样本门槛过滤订单。"
    return result


SAFE_FUNCTIONS = {
    "COUNT",
    "SUM",
    "AVG",
    "MIN",
    "MAX",
    "ROUND",
    "COALESCE",
    "NULLIF",
    "CAST",
    "TRY_CAST",
    "ABS",
    "LOWER",
    "UPPER",
    "TRIM",
    "LENGTH",
    "SUBSTRING",
    "DATE_TRUNC",
    "TIMESTAMP_TRUNC",
    "DATEDIFF",
    "DATE_DIFF",
    "EXTRACT",
    "CASE",
    "IF",
    "ROW_NUMBER",
    "RANK",
    "DENSE_RANK",
    "LAG",
    "LEAD",
    "TIME_TO_STR",
    "STRFTIME",
    "YEAR",
    "MONTH",
    "DAY",
    "FLOOR",
    "CEIL",
    "CEILING",
    "POWER",
    "SQRT",
    "STDDEV",
    "STDDEV_SAMP",
    "MEDIAN",
    "QUANTILE_CONT",
    "QUANTILE_DISC",
    "PERCENTILE_CONT",
    "PERCENTILE_DISC",
    "DATE",
    "GREATEST",
    "LEAST",
    "BOOL_AND",
    "BOOL_OR",
}


def validated_sql(sql):
    """用 SQL AST 校验只读表、函数和语句边界；不通过字符串拼接执行任意文件或管理命令。"""
    if not isinstance(sql, str) or len(sql) > current_limits().sql_max_chars:
        raise ValueError(f"SQL长度上限{current_limits().sql_max_chars}字符。")
    try:
        trees = sqlglot.parse(sql, read="duckdb")
    except sqlglot.errors.ParseError:
        raise ValueError("SQL语法无法解析，仅支持有效SELECT查询。") from None
    if len(trees) != 1 or not isinstance(trees[0], (exp.Select, exp.Union, exp.Intersect, exp.Except)):
        raise ValueError("只允许一条SELECT查询。")
    tree = trees[0]
    if any(
        n.key
        in [
            "insert",
            "update",
            "delete",
            "create",
            "drop",
            "alter",
            "command",
            "copy",
            "attach",
            "pragma",
            "into",
            "transaction",
        ]
        for n in tree.walk()
    ):
        raise ValueError("禁止写入和管理语句。")
    if any(n.args.get("recursive") for n in tree.find_all(exp.With)):
        raise ValueError("不支持递归查询。")
    ctes = {n.alias_or_name for n in tree.find_all(exp.CTE)}
    for table in tree.find_all(exp.Table):
        if (
            not isinstance(table.this, exp.Identifier)
            or table.name not in {"orders", "items", "payments"} | ctes
            or table.db
            or table.catalog
        ):
            raise ValueError("只能查询当前范围的orders、items、payments。")
    for fn in tree.find_all(exp.Func):
        if isinstance(fn, (exp.And, exp.Or, exp.Not)):
            continue
        if fn.sql_name() not in SAFE_FUNCTIONS:
            raise ValueError("SQL函数不在允许清单：" + fn.sql_name())
    if len(list(tree.find_all(exp.Join))) > 3:
        raise ValueError("最多3次JOIN。")
    return tree.sql(dialect="duckdb")


def query_sql(scope, sql, seller_id=""):
    """在限定事实表的内存 DuckDB 中查询。scope 是可访问数据上界，SQL 仍可进一步缩小范围。"""
    limits = current_limits()
    text = validated_sql(sql)
    s, o, i, p = frames(scope, seller_id)
    with duckdb.connect(
        ":memory:",
        config={
            "enable_external_access": False,
            "memory_limit": f"{limits.sql_memory_mb}MB",
            "threads": limits.sql_threads,
        },
    ) as con:
        con.register("orders", o)
        con.register("items", i)
        con.register("payments", p)
        timer = threading.Timer(limits.sql_timeout_seconds, con.interrupt)
        timer.daemon = True
        timer.start()
        try:
            df = con.execute("SELECT * FROM (" + text + ") AS bounded_result LIMIT " + str(limits.sql_rows + 1)).df()
        finally:
            timer.cancel()
    return clean(
        {
            "scope": s,
            "seller_id": seller_id,
            "sql": text,
            "rows": df.head(limits.sql_rows).to_dict("records"),
            "truncated": len(df) > limits.sql_rows,
            "row_limit": limits.sql_rows,
        }
    )

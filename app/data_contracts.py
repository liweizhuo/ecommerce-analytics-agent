"""Meaning and provenance of tool results, separate from business analysis choices.

SQL semantics are established only for a simple supported SELECT. Unknown lineage
remains visible as unknown; aliases are never treated as metric definitions.
"""

import copy
import math
from itertools import combinations

import sqlglot
from sqlglot import exp

VERSION = "data-contract-v1"


def metric(measure, unit, grain, expression=""):
    return {"measure": measure, "unit": unit, "grain": grain, "expression": expression}


def describe_result(tool, arguments, data, scope):
    scope = data.get("scope") or scope
    result = {
        "version": VERSION,
        "tool": tool,
        "query_scope": copy.deepcopy(scope),
        "coverage": "query_bounds_only",
        "entities": {
            "seller_id": data.get("seller_id", arguments.get("seller_id", "")),
            "seller_ids": data.get("seller_ids", []),
        },
        "population": {"order_attribution": "unknown", "status_filter": "unknown", "sql_predicate": ""},
        "metrics": {},
        "semantics_verified": False,
        "meaning_notes": [],
    }
    kind = data.get("intent") or data.get("kind") or tool
    if "sql" in data or tool == "readonly_sql":
        return sql_contract(result, data.get("sql") or arguments.get("sql", ""))
    single = (
        kind in {"seller_profile", "seller_peers", "seller_group_profile"}
        or bool(result["entities"]["seller_id"])
        or (kind == "ranking" and (data.get("group_by") or arguments.get("group")) == "seller")
    )
    result["population"] = {
        "order_attribution": "single_seller" if single else "all_orders",
        "status_filter": "all_statuses",
        "sql_predicate": "",
    }
    known = kind in {
        "seller_profile",
        "seller_peers",
        "seller_group_profile",
        "summary",
        "ranking",
        "trend",
        "status",
        "delivery",
        "ratings",
        "repeat",
        "payment",
    }
    result["semantics_verified"] = known
    if known:
        result["metrics"] = {
            "orders": metric("order_count", "orders", "distinct_order"),
            "buyers": metric("observed_buyers", "people", "distinct_customer_in_window"),
            "observed_months": metric("transaction_months", "months", "distinct_purchase_month"),
            "products": metric("transacted_skus", "skus", "distinct_transacted_product"),
            "delivered_item_value": metric("delivered_item_amount", "BRL", "delivered_item"),
            "late_rate": dict(
                metric("late_rate", "ratio", "eligible_delivered_order"),
                denominator="delivered_orders_with_actual_and_promised_dates",
            ),
            "low_rate": dict(metric("low_rating_rate", "ratio", "rated_order"), denominator="orders_with_valid_rating"),
        }
        result["meaning_notes"] = ["成交月份不等于开店时长；观察买家不等于生命周期新客；成交SKU不等于在售SKU。"]
    return result


def sql_contract(contract, sql):
    try:
        tree = sqlglot.parse_one(sql, read="duckdb")
    except sqlglot.errors.ParseError:
        contract["meaning_notes"].append("SQL来源无法解析，指标语义未知。")
        return contract
    tables = {table.name for table in tree.find_all(exp.Table)}
    contract["tables"] = sorted(tables)
    contract["population"]["sql_joins"] = [join.sql(dialect="duckdb") for join in tree.args.get("joins", [])]
    where = tree.args.get("where")
    contract["population"]["sql_predicate"] = where.this.sql(dialect="duckdb") if where else ""
    simple = (
        isinstance(tree, exp.Select)
        and not tree.args.get("with_")
        and not list(tree.find_all(exp.Subquery))
        and tables <= {"orders", "items", "payments"}
        and bool(tables)
        and len(list(tree.find_all(exp.Table))) == len(tables)
    )
    if not simple:
        contract["meaning_notes"].append("复杂SQL的数据血缘尚未核验；不能仅凭字段别名推断口径。")
        return contract
    single = False
    if where and not list(where.find_all(exp.Or)):
        single = any(
            isinstance(test.this, exp.Column)
            and test.this.name == "seller_count"
            and isinstance(test.expression, exp.Literal)
            and test.expression.this == "1"
            for test in where.find_all(exp.EQ)
        )
    contract["population"]["order_attribution"] = (
        "single_seller"
        if single or contract["entities"]["seller_id"]
        else "seller_item_participation"
        if "items" in tables
        else "all_orders"
    )
    # A non-empty predicate is not silently equated to the standard all-status population.
    statuses = (
        [
            test.expression.this
            for test in where.find_all(exp.EQ)
            if isinstance(test.this, exp.Column)
            and test.this.name == "order_status"
            and isinstance(test.expression, exp.Literal)
        ]
        if where
        else []
    )
    contract["population"]["status_filter"] = statuses or "not_explicitly_restricted"
    for projection in tree.expressions:
        name = projection.alias_or_name
        expression = projection.this if isinstance(projection, exp.Alias) else projection
        columns = {column.name for column in expression.find_all(exp.Column)}
        definition = None
        if isinstance(expression, exp.Count):
            distinct = isinstance(expression.this, exp.Distinct)
            plain_order_count = (
                not distinct
                and tables == {"orders"}
                and (
                    isinstance(expression.this, exp.Star)
                    or isinstance(expression.this, exp.Column)
                    and expression.this.name == "order_id"
                    or isinstance(expression.this, exp.Literal)
                )
            )
            if columns == {"order_id"} and distinct or plain_order_count:
                definition = metric("order_count", "orders", "distinct_order")
            elif columns == {"customer_unique_id"} and distinct:
                definition = metric("observed_buyers", "people", "distinct_customer_in_window")
            elif columns == {"product_id"} and distinct:
                definition = metric("transacted_skus", "skus", "distinct_transacted_product")
            elif not distinct and tables == {"items"}:
                definition = metric("item_row_count", "item_rows", "item_row")
        elif (
            isinstance(expression, (exp.Sum, exp.Avg))
            and columns <= {"price", "freight_value", "payment_value"}
            and columns
            and len(tables) == 1
        ):
            definition = metric(
                "item_price_mean" if isinstance(expression, exp.Avg) else "amount_sum",
                "BRL",
                "item_row" if "items" in tables else "payment_record",
            )
        if definition:
            definition["expression"] = expression.sql(dialect="duckdb")
            contract["metrics"][name] = definition
    # Individual metric definitions may be known even if other projections are not.
    contract["semantics_verified"] = bool(contract["metrics"])
    contract["meaning_notes"].append("SQL以实际表达式为准；订单明细归属可能含多商家订单，不等于单商家排名口径。")
    return contract


def comparison(left, right, field):
    differences = []
    a, b = left.get("metrics", {}).get(field), right.get("metrics", {}).get(field)
    if not a or not b:
        differences.append("unknown_metric")
    elif any(a[key] != b[key] for key in ("measure", "unit", "grain")):
        differences.append("metric_definition")
    if left.get("query_scope") != right.get("query_scope"):
        differences.append("query_scope")
    for key in ("order_attribution", "status_filter"):
        av, bv = left["population"][key], right["population"][key]
        # SQL without a status predicate has the same base statuses as standard tools.
        if key == "status_filter":
            av = "all_statuses" if av == "not_explicitly_restricted" else av
            bv = "all_statuses" if bv == "not_explicitly_restricted" else bv
        if av != bv or av == "unknown":
            differences.append(key)
    # Further SQL predicates may change the population; do not claim exact alignment.
    if left["population"].get("sql_predicate") != right["population"].get("sql_predicate") or left["population"].get(
        "sql_joins", []
    ) != right["population"].get("sql_joins", []):
        differences.append("additional_filters")
    return {"compatible": not differences, "differences": differences, "metric": field}


def evidence_context(evidence):
    sources = {
        ref: copy.deepcopy(
            data.get("data_contract")
            or describe_result(
                "readonly_sql" if "sql" in data else data.get("kind", data.get("intent", "unknown")),
                {},
                data,
                data.get("scope", {}),
            )
        )
        for ref, data in evidence.items()
    }
    incompatible = []
    for (ra, a), (rb, b) in combinations(sources.items(), 2):
        if "orders" not in a["metrics"] or "orders" not in b["metrics"]:
            continue
        result = comparison(a, b, "orders")
        if not result["compatible"]:
            incompatible.append(dict(result, left_source=ra, right_source=rb))
    return {
        "sources": sources,
        "incompatible_pairs": incompatible,
        "instruction": "口径不同的数据可分别讨论，不直接混算构成、占比或差额；未知不等于禁止分析。",
    }


def calculate_relation(evidence, left_source, left_path, right_source, right_path, operation):
    if left_source not in evidence or right_source not in evidence or operation not in {"share", "difference", "ratio"}:
        raise ValueError("计算需本轮真实证据和支持的运算。")

    def resolve(source, path):
        if not isinstance(path, list) or not path or not isinstance(path[-1], str):
            raise ValueError("请提供具体指标路径。")
        value = source
        try:
            for key in path:
                value = value[key]
        except (KeyError, IndexError, TypeError) as exc:
            raise ValueError("指标路径不存在。") from exc
        if type(value) not in {int, float} or not math.isfinite(value):
            raise ValueError("指标必须是有限数值。")
        return value

    a, b = resolve(evidence[left_source], left_path), resolve(evidence[right_source], right_path)
    context = evidence_context(evidence)["sources"]
    if left_path[-1] != right_path[-1]:
        raise ValueError("计算指标不同，需明确换算依据。")
    check = comparison(context[left_source], context[right_source], left_path[-1])
    fatal = (
        check["differences"]
        if operation == "share"
        else [
            difference
            for difference in check["differences"]
            if difference not in {"query_scope", "additional_filters", "status_filter"}
        ]
    )
    if fatal:
        raise ValueError("统计口径不能直接混算：" + ",".join(fatal))
    if operation == "share":
        same_value = left_source == right_source and left_path == right_path
        reconciled_partition = (
            left_source == right_source
            and len(left_path) == 4
            and left_path[0] in {"categories", "products"}
            and left_path[1] == "rows"
            and right_path == ["summary", "orders"]
            and evidence[left_source].get(left_path[0], {}).get("passed") is True
        )
        if not same_value and not reconciled_partition:
            raise ValueError("构成占比需要已核对的分子分母包含关系；对象间比较请使用ratio。")
    if operation != "difference" and b == 0:
        raise ValueError("分母为零。")
    value = a - b if operation == "difference" else a / b
    if not math.isfinite(value):
        raise ValueError("计算结果超出有限数值范围。")
    if operation == "share" and not 0 <= value <= 1:
        raise ValueError("构成占比超出范围，需要核实分子分母是否为包含关系。")
    return {
        "kind": "verified_calculation",
        "scope": copy.deepcopy(evidence[left_source].get("scope", {})),
        "operation": operation,
        "unit": context[left_source]["metrics"][left_path[-1]]["unit"] if operation == "difference" else "ratio",
        "value": value,
        "comparability_notes": check["differences"],
        "source_scopes": {ref: context[ref]["query_scope"] for ref in {left_source, right_source}},
        "source_paths": [{"source": left_source, "path": left_path}, {"source": right_source, "path": right_path}],
        "note": "同口径数值计算；不自动证明因果或跨对象的构成关系。",
    }

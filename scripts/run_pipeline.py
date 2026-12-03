"""Reproducible offline Olist audit, DuckDB modeling and evidence-backed case. No LLM."""

import hashlib
import html
import json
import math
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "data/database/olist.duckdb"
SOURCES = {
    "customers": "olist_customers_dataset.csv",
    "geolocation": "olist_geolocation_dataset.csv",
    "items": "olist_order_items_dataset.csv",
    "payments": "olist_order_payments_dataset.csv",
    "reviews": "olist_order_reviews_dataset.csv",
    "orders": "olist_orders_dataset.csv",
    "products": "olist_products_dataset.csv",
    "sellers": "olist_sellers_dataset.csv",
    "category_translation": "product_category_name_translation.csv",
}
KEYS = {
    "customers": ["customer_id"],
    "orders": ["order_id"],
    "products": ["product_id"],
    "sellers": ["seller_id"],
    "items": ["order_id", "order_item_id"],
    "payments": ["order_id", "payment_sequential"],
    "category_translation": ["product_category_name"],
}


def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str, allow_nan=False), encoding="utf-8")


def rows(con, sql):
    cur = con.execute(sql)
    return [dict(zip([x[0] for x in cur.description], r)) for r in cur.fetchall()]


def scalar(con, sql):
    return con.execute(sql).fetchone()[0]


def md_table(records, columns=None):
    if not records:
        return "无记录。"
    columns = columns or list(records[0])

    def cell(v):
        if v is None:
            return "—"
        if isinstance(v, float):
            return f"{v:.4f}"
        return str(v).replace("|", " / ").replace("\n", " ")

    return "\n".join(
        ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
        + ["| " + " | ".join(cell(r.get(c)) for c in columns) + " |" for r in records]
    )


def export_csv(con, query, path):
    target = str(path).replace("\\", "/").replace("'", "''")
    con.execute(f"COPY ({query}) TO '{target}' (HEADER, DELIMITER ',')")


def pct(value):
    return "不可计算" if value is None else f"{value:.2%}"


def main():
    start = time.perf_counter()
    con = duckdb.connect(str(DB))
    con.execute("SET memory_limit='2GB'")
    con.execute("SET threads=4")
    temp = str(ROOT / "data/processed/duckdb_temp").replace("\\", "/")
    con.execute(f"SET temp_directory='{temp}'")
    audit = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "tables": {},
        "foreign_keys": [],
        "timestamp_issues": {},
        "runtime": {"python": platform.python_version(), "duckdb": duckdb.__version__},
    }
    print("Importing and auditing 9 CSV files...", flush=True)
    for name, filename in SOURCES.items():
        path = ROOT / "data/raw" / filename
        if not path.exists():
            raise FileNotFoundError(f"Missing {filename}; run download_data.py")
        escaped = str(path).replace("\\", "/").replace("'", "''")
        table = "raw_" + name
        con.execute(
            f"CREATE OR REPLACE TABLE {table} AS SELECT * FROM read_csv('{escaped}',header=true,all_varchar=true,strict_mode=true)"
        )
        cols = [r[0] for r in con.execute(f"DESCRIBE {table}").fetchall()]
        n = scalar(con, f"SELECT count(*) FROM {table}")
        distinct = scalar(con, f"SELECT count(*) FROM (SELECT DISTINCT * FROM {table})")
        missing = {
            c: scalar(con, f'SELECT count(*) FROM {table} WHERE "{c}" IS NULL OR trim("{c}")=\'\'') for c in cols
        }
        entry = {
            "rows": n,
            "bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "columns": cols,
            "missing": missing,
            "exact_duplicate_rows": n - distinct,
        }
        if name in KEYS:
            keys = ",".join(KEYS[name])
            entry["duplicate_key_groups"] = scalar(
                con, f"SELECT count(*) FROM (SELECT {keys} FROM {table} GROUP BY {keys} HAVING count(*)>1)"
            )
            if entry["duplicate_key_groups"]:
                raise RuntimeError(f"Unexpected duplicate primary key in {table}")
        audit["tables"][name] = entry
        print(f"  {name}: {n:,} rows", flush=True)
    fk_specs = [
        ("orders", "customer_id", "customers", "customer_id"),
        ("items", "order_id", "orders", "order_id"),
        ("items", "product_id", "products", "product_id"),
        ("items", "seller_id", "sellers", "seller_id"),
        ("reviews", "order_id", "orders", "order_id"),
        ("payments", "order_id", "orders", "order_id"),
    ]
    for child, ck, parent, pk in fk_specs:
        missing = scalar(
            con, f"SELECT count(*) FROM raw_{child} c LEFT JOIN raw_{parent} p ON c.{ck}=p.{pk} WHERE p.{pk} IS NULL"
        )
        audit["foreign_keys"].append({"relationship": f"{child}.{ck} -> {parent}.{pk}", "unmatched_rows": missing})
    for table, cols in {
        "orders": [
            "order_purchase_timestamp",
            "order_approved_at",
            "order_delivered_carrier_date",
            "order_delivered_customer_date",
            "order_estimated_delivery_date",
        ],
        "reviews": ["review_creation_date", "review_answer_timestamp"],
        "items": ["shipping_limit_date"],
    }.items():
        for col in cols:
            audit["timestamp_issues"][table + "." + col] = scalar(
                con,
                f"SELECT count(*) FROM raw_{table} WHERE {col} IS NOT NULL AND try_cast({col} AS TIMESTAMP) IS NULL",
            )
    audit["review_history"] = {
        "duplicate_review_id_groups": scalar(
            con, "SELECT count(*) FROM (SELECT review_id FROM raw_reviews GROUP BY review_id HAVING count(*)>1)"
        ),
        "orders_with_multiple_reviews": scalar(
            con, "SELECT count(*) FROM (SELECT order_id FROM raw_reviews GROUP BY order_id HAVING count(*)>1)"
        ),
        "out_of_range_scores": scalar(
            con,
            "SELECT count(*) FROM raw_reviews WHERE try_cast(review_score AS INTEGER) NOT BETWEEN 1 AND 5 OR try_cast(review_score AS INTEGER) IS NULL",
        ),
    }
    print("Building order-grain models...", flush=True)
    con.execute((ROOT / "scripts/build_models.sql").read_text(encoding="utf-8-sig"))
    overview = rows(
        con,
        """SELECT count(*) orders,min(purchased_at) first_purchase,max(purchased_at) last_purchase,
 count(*) FILTER(WHERE order_status='delivered') delivered_orders,
 count(*) FILTER(WHERE valid_review) rated_orders,count(*) FILTER(WHERE valid_review AND has_text) text_rated_orders,
 count(*) FILTER(WHERE low_score) low_score_orders,avg(cast(low_score AS INTEGER)) low_score_rate,
 count(is_late) delivery_eligible_orders,count(*) FILTER(WHERE is_late) late_orders,avg(cast(is_late AS INTEGER)) late_rate,
 count(*) FILTER(WHERE category_count>1) multi_category_orders,count(*) FILTER(WHERE seller_count>1) multi_seller_orders,
 count(*) FILTER(WHERE item_count IS NULL) no_item_orders,
 count(*) FILTER(WHERE delivered_at<purchased_at) invalid_delivery_sequence_orders
 FROM fact_order""",
    )[0]
    audit["overview"] = overview
    audit["status_distribution"] = rows(
        con, "SELECT order_status,count(*) orders FROM fact_order GROUP BY order_status ORDER BY orders DESC"
    )
    # Robust rates are defined only over valid reviews / evaluable delivered orders.
    pop = rows(
        con,
        "SELECT count(*) n,sum(cast(low_score AS INTEGER)) low,avg(cast(low_score AS INTEGER)) low_rate,avg(cast(is_late AS INTEGER)) late_rate FROM diagnosis_population",
    )[0]
    groups = rows(
        con,
        "SELECT CASE WHEN is_late THEN '延迟送达' ELSE '准时送达' END delivery_group,count(*) n,sum(cast(low_score AS INTEGER)) low,avg(cast(low_score AS INTEGER)) low_rate FROM diagnosis_population GROUP BY is_late ORDER BY is_late DESC",
    )
    case_categories = rows(
        con,
        "SELECT * FROM mart_category WHERE rated_orders>=200 ORDER BY low_score_rate DESC,rated_orders DESC LIMIT 10",
    )
    for r in case_categories:
        r["late_low_rate"] = r["late_low"] / r["late_orders"] if r["late_orders"] else None
        r["ontime_low_rate"] = r["ontime_low"] / r["ontime_orders"] if r["ontime_orders"] else None
        r["both_groups_at_least_30"] = r["late_orders"] >= 30 and r["ontime_orders"] >= 30
    late = next(r for r in groups if r["delivery_group"] == "延迟送达")
    ontime = next(r for r in groups if r["delivery_group"] == "准时送达")
    a, b, c, d = late["low"], late["n"] - late["low"], ontime["low"], ontime["n"] - ontime["low"]
    aa, bb, cc, dd = (a + 0.5, b + 0.5, c + 0.5, d + 0.5) if min(a, b, c, d) == 0 else (a, b, c, d)
    odds = aa * dd / (bb * cc)
    se = math.sqrt(1 / aa + 1 / bb + 1 / cc + 1 / dd)
    association = {
        "odds_ratio": odds,
        "approximate_95pct_ci": [math.exp(math.log(odds) - 1.96 * se), math.exp(math.log(odds) + 1.96 * se)],
        "risk_difference_pp": 100 * (late["low_rate"] - ontime["low_rate"]),
        "note": "Unadjusted descriptive association; not causal. Repeated customers/sellers violate simple independence; CI is exploratory.",
    }
    # Evidence samples are illustrative; not representative labels or verified causes.
    evidence = rows(
        con,
        """SELECT order_id,review_id,single_category category,is_late,review_score,delay_calendar_days,review_comment_message
 FROM diagnosis_population WHERE low_score AND has_text
 ORDER BY is_late DESC,delay_calendar_days DESC,order_id LIMIT 12""",
    )
    sql_case = """SELECT category,rated_orders,low_score_orders,round(100*low_score_rate,2) low_score_pct,
 late_orders,round(100*late_rate,2) late_pct,late_low,ontime_orders,ontime_low
 FROM mart_category WHERE rated_orders>=200 ORDER BY low_score_rate DESC,rated_orders DESC LIMIT 10;"""
    (ROOT / "evaluation/case_queries.sql").write_text(sql_case + "\n", encoding="utf-8")
    exports = {
        "monthly_metrics": "SELECT * FROM mart_monthly ORDER BY purchase_month",
        "category_metrics": "SELECT * FROM mart_category ORDER BY rated_orders DESC",
        "seller_metrics": "SELECT * FROM mart_seller ORDER BY rated_orders DESC",
        "diagnosis_evidence": "SELECT order_id,review_id,single_category,review_score,is_late,delay_calendar_days,review_comment_message FROM diagnosis_population WHERE low_score AND has_text ORDER BY order_id LIMIT 500",
    }
    for name, query in exports.items():
        export_csv(con, query, ROOT / f"outputs/{name}.csv")
    for table in ["fact_order", "review_canonical", "dim_product"]:
        path = str(ROOT / f"data/processed/{table}.parquet").replace("\\", "/")
        con.execute(f"COPY {table} TO '{path}' (FORMAT PARQUET, COMPRESSION ZSTD)")
    # Ground truths: exact SQL and results are saved for later Agent evaluation.
    questions = [
        ("Q01", "数据共有多少订单？", "SELECT count(*) AS orders FROM fact_order"),
        (
            "Q02",
            "订单状态如何分布？",
            "SELECT order_status,count(*) AS orders FROM fact_order GROUP BY order_status ORDER BY order_status",
        ),
        (
            "Q03",
            "有效评价数、低评分数和比例？",
            "SELECT count(*) FILTER(WHERE valid_review) rated_orders,count(*) FILTER(WHERE low_score) low_orders,avg(cast(low_score AS INTEGER)) low_rate FROM fact_order",
        ),
        (
            "Q04",
            "可判断延迟的已送达订单中，延迟率是多少？",
            "SELECT count(is_late) eligible,count(*) FILTER(WHERE is_late) late,avg(cast(is_late AS INTEGER)) late_rate FROM fact_order",
        ),
        ("Q05", "每个购买月份的评价与履约指标？", "SELECT * FROM mart_monthly ORDER BY purchase_month"),
        ("Q06", "至少200个有效分析样本的品类中，哪些低评分比例最高？", sql_case.strip().rstrip(";")),
        (
            "Q07",
            "延迟与准时订单低评分比例有什么差异？",
            "SELECT is_late,count(*) n,sum(cast(low_score AS INTEGER)) low,avg(cast(low_score AS INTEGER)) low_rate FROM diagnosis_population GROUP BY is_late ORDER BY is_late",
        ),
        (
            "Q08",
            "有多少多商家和多品类订单？",
            "SELECT count(*) FILTER(WHERE seller_count>1) multi_seller,count(*) FILTER(WHERE category_count>1) multi_category FROM fact_order",
        ),
        ("Q09", "有多少有效评价包含非空正文？", "SELECT count(*) n FROM fact_order WHERE valid_review AND has_text"),
        (
            "Q10",
            "单商家订单至少200个的商家，哪些低评分较多？",
            "SELECT * FROM mart_seller WHERE rated_orders>=200 ORDER BY low_score_orders DESC,seller_id LIMIT 10",
        ),
    ]
    baselines = [{"id": qid, "question": q, "sql": sql, "expected": rows(con, sql)} for qid, q, sql in questions]
    baselines.extend(
        [
            {
                "id": "Q11",
                "question": "哪个品类利润最高？",
                "expected_behavior": "拒绝计算真实利润，说明缺少成本数据。",
            },
            {
                "id": "Q12",
                "question": "配送延迟是否导致差评？",
                "expected_behavior": "只能报告相关性，说明混杂因素、评价选择偏差和归因限制。",
            },
        ]
    )
    dump(ROOT / "evaluation/baseline_answers.json", baselines)
    dump(
        ROOT / "outputs/diagnosis_case.json",
        {
            "population": pop,
            "delivery_comparison": groups,
            "association": association,
            "category_ranking": case_categories,
            "evidence": evidence,
        },
    )
    audit["elapsed_seconds"] = round(time.perf_counter() - start, 2)
    dump(ROOT / "docs/data_audit.json", audit)
    audit_md = f"""# Olist 数据审计报告\n\n生成时间（UTC）：{audit["generated_utc"]}\n\n## 实测规模\n\n"""
    audit_md += md_table(
        [
            {
                "表": k,
                "记录数": v["rows"],
                "文件MB": round(v["bytes"] / 1e6, 2),
                "整行重复": v["exact_duplicate_rows"],
                "主键重复组": v.get("duplicate_key_groups", "未定义主键"),
            }
            for k, v in audit["tables"].items()
        ]
    )
    audit_md += "\n\n## 订单级概况\n\n" + md_table([{"指标": k, "值": v} for k, v in overview.items()])
    audit_md += "\n\n## 关联完整性\n\n" + md_table(audit["foreign_keys"])
    audit_md += "\n\n## 评价历史与清洗策略\n\n" + md_table([audit["review_history"]])
    audit_md += "\n\n评价按订单取最新答复时间，其次创建时间；稳定排序解决并列。原始记录全部保留。正文非空不代表具有诊断价值；未进行语言识别、机器翻译、情感或主题分类。\n"
    audit_md += "\n## 时间字段解析异常\n\n" + md_table(
        [{"字段": k, "异常记录": v} for k, v in audit["timestamp_issues"].items()]
    )
    audit_md += "\n\n## 缺失值与字段字典\n\n"
    for name, v in audit["tables"].items():
        audit_md += (
            f"### {name}\n\n"
            + md_table(
                [{"字段": c, "空值数": v["missing"][c], "空值率": v["missing"][c] / v["rows"]} for c in v["columns"]]
            )
            + "\n\n"
        )
    audit_md += (
        "地理位置邮编不是唯一键，第一版保留原始数据，不直接按邮编连接订单。全部原始CSV的SHA256记录在data_audit.json。\n"
    )
    (ROOT / "docs/data_audit.md").write_text(audit_md, encoding="utf-8")
    cat_short = [
        {
            "品类": r["category"],
            "有效订单": r["rated_orders"],
            "低评分订单": r["low_score_orders"],
            "低评分比例": pct(r["low_score_rate"]),
            "延迟率": pct(r["late_rate"]),
            "延迟组低评分": pct(r["late_low_rate"]),
            "准时组低评分": pct(r["ontime_low_rate"]),
            "两组各>=30": r["both_groups_at_least_30"],
        }
        for r in case_categories
    ]
    case_md = f"""# 诊断案例：哪些品类低评分较高，与配送延迟有何关联？\n\n## 范围与口径\n\n使用全部历史数据，不代表当前经营。低评分为1—2星。分析总体限制为已送达、可判断延迟、有有效评价、单一已知品类订单，共 **{pop["n"]:,}** 单。按购买时间分组；评价与履约信息为最终历史状态，不模拟实时预测。\n\n## 事实\n\n- 分析总体低评分比例：**{pct(pop["low_rate"])}**。\n- 延迟组：{late["n"]:,}单，低评分{late["low"]:,}单，比例 **{pct(late["low_rate"])}**。\n- 准时组：{ontime["n"]:,}单，低评分{ontime["low"]:,}单，比例 **{pct(ontime["low_rate"])}**。\n- 未调整比例差：**{association["risk_difference_pp"]:.2f}个百分点**。\n\n## 品类检查清单\n\n最低样本量200单，按低评分比例排序；不是因果排名，也不是已经验证的整改优先级。\n\n"""
    case_md += md_table(cat_short)
    case_md += "\n\n## 下一步检查建议\n\n1. 结合低评分比例和涉及订单量选择重点品类，避免只关注极小样本。\n2. 对两组样本充足的品类进一步按购买月份、地区、商家、商品结构分层对比。\n3. 将总耗时拆成购买到交承运商、交承运商到送达；前者不等于纯仓库处理时间。\n4. 阅读相关原文，核查是否提及配送、包装、质量等；当前未使用大模型，不能宣称已经识别主题占比。\n5. 只有单商家订单才进入商家排名，多商家订单不强制归责。\n"
    case_md += "\n## 证据样本\n\n以下刻意选取延迟较长的低评分案例，非随机样本，不能代表总体；按order_id及review_id可在数据库复核。未自动翻译。\n\n"
    for r in evidence:
        case_md += f"- 订单 `{r['order_id']}`；评价 `{r['review_id']}`；品类 {r['category']}；{r['review_score']}星；延迟{r['delay_calendar_days']}天。\n  - 葡语原文：{str(r['review_comment_message']).replace(chr(10), ' ')}\n"
    case_md += "\n## 结论边界\n\n结果只能说明关联，未排除品类、地区、时间、商家及客户结构混杂；只覆盖留下评价的订单。多商品订单即便同品类，也不能把整单差评归给特定商品。不能把未送达订单按电脑当前日期认定逾期，不计算缺少成本数据的真实利润。\n\n复核SQL：evaluation/case_queries.sql；结构化结果：outputs/diagnosis_case.json；原文样本：outputs/diagnosis_evidence.csv。\n"
    (ROOT / "outputs/diagnosis_case.md").write_text(case_md, encoding="utf-8")
    # Standalone HTML: no external scripts, no server, no data upload.
    sections = []
    for para in case_md.split("\n\n"):
        sections.append("<pre>" + html.escape(para) + "</pre>")
    html_doc = (
        '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Olist 履约与低评分诊断</title><style>body{font:16px/1.8 system-ui,"Microsoft YaHei",sans-serif;background:#f4f6fa;color:#182330;margin:0}main{max-width:1200px;margin:32px auto;padding:32px;background:white;border-radius:12px}pre{font:inherit;white-space:pre-wrap;overflow-wrap:anywhere;border-bottom:1px solid #e3e8ef;padding-bottom:16px}header{color:#176d61}</style><main><header>真实数据 · 离线分析 · 尚未接入大模型</header>'
        + "".join(sections)
        + "</main></html>"
    )
    (ROOT / "outputs/diagnosis_case.html").write_text(html_doc, encoding="utf-8")
    print(
        json.dumps(
            {
                "overview": overview,
                "analysis_population": pop,
                "delivery_groups": groups,
                "elapsed_seconds": audit["elapsed_seconds"],
            },
            ensure_ascii=False,
            default=str,
            indent=2,
        ),
        flush=True,
    )
    con.execute("CHECKPOINT")
    con.close()


if __name__ == "__main__":
    main()

"""Standalone command-line script; import has no execution side effects."""

if __name__ == "__main__":
    import html
    import json
    from pathlib import Path

    import duckdb

    ROOT = Path(__file__).resolve().parents[1]

    def write(name, text):
        (ROOT / name).write_text(text, encoding="utf-8")

    def esc(v):
        return html.escape(str(v))

    case = json.loads((ROOT / "outputs/diagnosis_case.json").read_text(encoding="utf-8"))
    audit = json.loads((ROOT / "docs/data_audit.json").read_text(encoding="utf-8"))
    manifest = json.loads((ROOT / "docs/data_source_manifest.json").read_text(encoding="utf-8"))
    verify = json.loads((ROOT / "evaluation/verification_results.json").read_text(encoding="utf-8"))
    con = duckdb.connect(str(ROOT / "data/database/olist.duckdb"), read_only=True)
    meta = []
    for table in [
        "raw_orders",
        "raw_items",
        "raw_payments",
        "raw_reviews",
        "dim_product",
        "review_canonical",
        "fact_order",
        "mart_monthly",
        "mart_category",
        "mart_seller",
    ]:
        fields = con.execute(f"DESCRIBE {table}").fetchall()
        meta.append(
            f"## {table}\n\n记录数：{con.execute(f'SELECT count(*) FROM {table}').fetchone()[0]:,}\n\n| 字段 | 类型 |\n|---|---|\n"
            + "\n".join(f"| {r[0]} | {r[1]} |" for r in fields)
        )
    write("docs/data_dictionary.md", "# 数据字典\n\n" + "\n\n".join(meta))
    metrics = {
        "low_score": {
            "definition": "canonical review_score in [1,2]",
            "denominator": "canonical review_score in [1,5]",
        },
        "late_rate": {
            "definition": "date(delivered_at)>date(estimated_at)",
            "denominator": "order_status='delivered' AND delivered_at>=purchased_at AND estimated_at IS NOT NULL",
        },
        "review_selection": "Per order: latest answer timestamp, latest creation date, review_id desc, score desc, message desc, title desc. History preserved.",
        "category_analysis_population": "Single known category, valid canonical review, delivery eligibility. Does not attribute whole-order complaints to specific items.",
        "seller_analysis_population": "Single seller, valid canonical review, delivery eligibility.",
        "case_min_category_orders": 200,
        "case_subgroup_caution_threshold": 30,
        "time_semantics": "Purchase cohort; final historical fulfillment and review outcomes. Not point-in-time monitoring or forecasting.",
        "currency": "BRL; item/payment amounts are not net profit or platform revenue.",
        "text_semantics": "Nonblank review body only. Portuguese original, no LLM labels or automatic translation in steps 1-4.",
    }
    write("configs/metrics.json", json.dumps(metrics, ensure_ascii=False, indent=2))
    write(
        "docs/verification.md",
        f"""# 验证结果

    12项验证：{"全部通过" if verify["passed"] else "存在失败"}。

    独立Pandas复算最新评价、低评分分母及日历日延迟；检查订单唯一粒度、商品/运费/支付汇总无放大、分析总体分区完整性、外键、原始SHA256、保存的基准答案和评论原文一致性。

    自动化细节：evaluation/verification_results.json。

    数据流水线本次运行约{audit["elapsed_seconds"]}秒（不含下载、环境安装和人工检查）。这不是交互Agent性能，未测量峰值内存。

    下载ZIP：{manifest["archive_bytes"] / 1024**2:.2f} MiB；CSV合计：{sum(f["bytes"] for f in manifest["files"]) / 1024**2:.2f} MiB。
    """,
    )

    # Human-readable standalone report.
    def table(headers, records):
        return (
            '<div class="scroll"><table><thead><tr>'
            + "".join("<th>" + esc(x) + "</th>" for x in headers)
            + "</tr></thead><tbody>"
            + "".join("<tr>" + "".join("<td>" + esc(x) + "</td>" for x in r) + "</tr>" for r in records)
            + "</tbody></table></div>"
        )

    def percent(x):
        return "—" if x is None else f"{x:.2%}"

    pop = case["population"]
    comp = case["delivery_comparison"]
    cats = case["category_ranking"]
    ov = audit["overview"]
    bar = ""
    for g in comp:
        bar += f'<div class="barline"><b>{esc(g["delivery_group"])}</b><div class="bartrack"><span style="width:{g["low_rate"] * 100:.2f}%"></span></div><strong>{percent(g["low_rate"])}</strong></div><p class="muted">{g["low"]:,} / {g["n"]:,} 个有效订单为1—2星</p>'
    cat_rows = [
        [
            x["category"],
            f"{x['rated_orders']:,}",
            f"{x['low_score_orders']:,}",
            percent(x["low_score_rate"]),
            percent(x["late_rate"]),
            percent(x["late_low_rate"]),
            percent(x["ontime_low_rate"]),
            "足够作描述性比较" if x["both_groups_at_least_30"] else "小子组，谨慎",
        ]
        for x in cats
    ]
    files_rows = [[f["name"], f"{f['bytes'] / 1024**2:.2f} MiB"] for f in manifest["files"]]
    evidence = ""
    for e in case["evidence"][:8]:
        evidence += f'<details><summary>{esc(e["category"])} · {e["review_score"]}星 · 延迟{e["delay_calendar_days"]}天</summary><p>订单：<code>{esc(e["order_id"])}</code><br>评价：<code>{esc(e["review_id"])}</code></p><blockquote lang="pt">{esc(e["review_comment_message"])}</blockquote></details>'
    size_db = (ROOT / "data/database/olist.duckdb").stat().st_size / 1024**2
    page = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Olist 客户反馈与履约诊断｜首个案例</title><style>
    :root{{color-scheme:light}}*{{box-sizing:border-box}}body{{margin:0;background:#f1f5f9;color:#162638;font:15px/1.75 system-ui,'Microsoft YaHei',sans-serif}}main{{max-width:1240px;margin:auto;padding:36px 24px}}h1{{font-size:30px;line-height:1.4;margin:10px 0}}h2{{font-size:21px;margin:0 0 14px}}.tag{{color:#08796c;font-weight:700;letter-spacing:1px}}.muted{{color:#586779;font-size:13px}}.card{{background:white;border:1px solid #dde5ed;border-radius:14px;padding:24px;margin:20px 0}}.grid{{display:grid;grid-template-columns:repeat(4,1fr);gap:14px}}.stat{{background:white;border-radius:12px;padding:20px;border:1px solid #dde5ed}}.stat strong{{display:block;font-size:27px}}.notice{{border-left:4px solid #b7791f;background:#fff7e9;padding:16px 20px}}.scroll{{overflow:auto}}table{{border-collapse:collapse;width:100%;font-size:13px}}th,td{{padding:11px 12px;border-bottom:1px solid #e5eaf0;text-align:left;vertical-align:top}}th{{background:#edf3f7;white-space:nowrap}}.barline{{display:flex;align-items:center;gap:18px}}.bartrack{{flex:1;background:#edf2f6;height:20px;border-radius:5px;overflow:hidden}}.bartrack span{{display:block;background:#168b7b;height:100%}}details{{border-top:1px solid #e5eaf0;padding:14px 0}}summary{{cursor:pointer;font-weight:600}}blockquote{{margin:12px 0;background:#f5f8fb;padding:14px;border-left:3px solid #8aa3b8}}code{{overflow-wrap:anywhere}}a{{color:#096f86}}@media(max-width:700px){{main{{padding:20px 12px}}.grid{{grid-template-columns:repeat(2,1fr)}}.card{{padding:18px}}h1{{font-size:24px}}}}@media print{{body{{background:white}}details{{display:block}}.card{{break-inside:avoid}}}}
    </style></head><body><main><header><div class="tag">OLIST · 离线诊断案例 · 前四步</div><h1>哪些品类低评分较高，<br>与配送延迟有什么关联？</h1><p class="muted">真实历史数据：2016—2018年｜中文报告，保留葡语原文｜未接入大模型、无自动主题分类</p></header>
    <div class="grid"><div class="stat">全部订单<strong>{ov["orders"]:,}</strong></div><div class="stat">原始评价记录<strong>{audit["tables"]["reviews"]["rows"]:,}</strong></div><div class="stat">有正文的有效订单评价<strong>{ov["text_rated_orders"]:,}</strong></div><div class="stat">本案例分析订单<strong>{pop["n"]:,}</strong></div></div>
    <section class="card"><h2>1. 核心发现：延迟组低评分比例更高</h2>{bar}<div class="notice">两组低评分比例相差 <b>{case["association"]["risk_difference_pp"]:.2f} 个百分点</b>。这是未调整的历史关联，不能认定延迟配送导致差评；地区、商家、品类、月份及评价选择偏差都可能影响结果。</div></section>
    <section class="card"><h2>2. 品类检查清单</h2><p>分析总体：已送达、可判断延迟、有有效评价、单一已知品类订单。最低200单，按低评分比例排序。优先级仍需结合订单量和原文核查，不是已验证的整改结论。</p>{table(["品类", "有效订单", "低评分订单", "低评分比例", "延迟率", "延迟组低评分", "准时组低评分", "子组提示"], cat_rows)}</section>
    <section class="card"><h2>3. 建议检查顺序</h2><ol><li>兼顾低评分比例与涉及订单量，确定需进一步核查的品类。</li><li>按月份、地区和单商家订单分层，排查是否由样本结构变化造成。</li><li>拆分购买至交承运商、交承运商至送达耗时；前者不等于纯仓库处理。</li><li>核查评论是否支持配送、包装或商品问题；后续再接大模型做系统分类。</li></ol></section>
    <section class="card"><h2>4. 原文证据</h2><p class="muted">以下刻意抽取延迟较长的低评分订单，非随机样本。只能说明个案，不能估计全体客户诉求占比。未机器翻译。</p>{evidence}</section>
    <section class="card"><h2>5. 数据质量与复核</h2><ul><li>{audit["review_history"]["orders_with_multiple_reviews"]}个订单有多条评价，按最新答复时间选一条；完整历史保留。</li><li>{ov["multi_seller_orders"]:,}个多商家订单、{ov["multi_category_orders"]:,}个多品类订单，分别从对应归责排名排除。</li><li>{ov["no_item_orders"]}个订单无商品明细，保留主表，不强行补齐。</li><li>6组核心外键关联均无失配，商品金额和支付汇总未因连接放大。</li><li>12项自动验证{"全部通过" if verify["passed"] else "尚未通过"}；独立Pandas核对评价选择及延迟计算。</li></ul><p>本次流水线运行 {audit["elapsed_seconds"]}秒，不含下载和安装；数据库约{size_db:.1f} MiB。未测峰值内存。</p><p><a href="../docs/data_audit.md">审计报告</a> · <a href="../docs/business_logic.md">业务口径</a> · <a href="../evaluation/case_queries.sql">案例SQL</a> · <a href="category_metrics.csv">品类CSV</a> · <a href="monthly_metrics.csv">月度CSV</a> · <a href="seller_metrics.csv">商家CSV</a></p></section>
    <section class="card"><h2>6. 来源与使用范围</h2><p>Olist 官方Kaggle数据，CC BY-NC-SA 4.0，按非商业作品使用并署名。本报告不支持真实利润、库存或因果效果判断。ZIP {manifest["archive_bytes"] / 1024**2:.2f} MiB，CSV总计{sum(f["bytes"] for f in manifest["files"]) / 1024**2:.2f} MiB。</p>{table(["原始文件", "实测大小"], files_rows)}<p class="muted">仅本地静态HTML，无外部脚本、字体或网络请求，不是交互Agent应用。</p></section></main></body></html>"""
    write("outputs/diagnosis_case.html", page)
    con.close()
    print(
        json.dumps(
            {
                "html": "outputs/diagnosis_case.html",
                "database_mib": round(size_db, 2),
                "verification_passed": verify["passed"],
            },
            indent=2,
        )
    )

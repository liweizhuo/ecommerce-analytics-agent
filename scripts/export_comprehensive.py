"""Standalone command-line script; import has no execution side effects."""

if __name__ == "__main__":
    import html
    import json
    import sys
    from pathlib import Path

    import pandas as pd

    ROOT = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(ROOT / "app"))
    from analytics import (
        MODULES,
        category_sales,
        delivery_stages,
        diagnostics,
        grouped,
        load_data,
        monthly,
        observations,
        payment_stats,
        repeat_customers,
        summary,
    )
    from deep_analytics import deep_sections

    o, i, p = load_data()
    start = o.purchased_at.min().date()
    end = o.purchased_at.max().date()
    out = ROOT / "outputs/analysis"
    out.mkdir(exist_ok=True)
    repeat, cohorts = repeat_customers(o, end)
    tables = {
        "经营总览": monthly(o),
        "订单状态分析": o.groupby(["order_month", "status_label"]).size().reset_index(name="订单数"),
        "履约分析": delivery_stages(o),
        "客户反馈分析": o.loc[o.valid_review.fillna(False)]
        .groupby("review_score")
        .size()
        .reset_index(name="评价订单数"),
        "商品与品类分析": category_sales(i, o),
        "商家分析": grouped(o[o.seller_count.eq(1)], "single_seller_id", 100),
        "地区分析": grouped(o, "customer_state", 100),
        "客户与复购分析": cohorts,
        "支付与运费分析": payment_stats(p, o),
        "综合诊断": diagnostics(o, 100),
    }
    report = [
        "# 电商经营与客户体验：综合分析\n",
        f"范围：{start}至{end}；全部客户州与品类；分组展示门槛100单。\n",
        "这是本地统计分析，不是大模型报告。未做评论主题分类和翻译。\n",
    ]
    sections = []
    for n, module in enumerate(MODULES, 1):
        df = tables[module]
        df.to_csv(out / f"{n:02d}.csv", index=False, encoding="utf-8-sig")
        notes = observations(module, o, i, p, 100, end)
        report.extend(
            [f"## {n}. {module}\n"] + ["- " + note for note in notes] + [f"\n明细：outputs/analysis/{n:02d}.csv\n"]
        )
        display = df.head(15).copy()
        for c in display.columns:
            if c.endswith("_rate") or "比例" in c or "占比" in c or "复购率" in c:
                display[c] = display[c].map(lambda v: "—" if pd.isna(v) else f"{v:.2%}")
        sections.append(
            f'<section id="m{n}"><h2>{n}. {html.escape(module)}</h2>'
            + "".join("<p>" + html.escape(t) + "</p>" for t in notes)
            + '<div class="scroll">'
            + display.to_html(index=False, escape=True, border=0)
            + "</div>"
            + f'<p><a href="analysis/{n:02d}.csv">下载完整CSV</a></p></section>'
        )

    # Extend each module with the same four business analyses as the live dashboard.
    inventory = []
    for n, module in enumerate(MODULES, 1):
        extra = []
        parts = deep_sections(module, o, i, p, start, end, 100)
        for j, part in enumerate(parts, 1):
            data = part["table"]
            filename = f"deep_{n:02d}_{j:02d}.csv"
            data.to_csv(out / filename, index=False, encoding="utf-8-sig")
            inventory.append(
                {
                    "module": module,
                    "title": part["title"],
                    "question": part["question"],
                    "rows": len(data),
                    "file": filename,
                    "note": part["note"],
                }
            )
            report.extend(
                [
                    f"### {module} / {part['title']}\n",
                    part["question"],
                    part["note"],
                    f"完整表：outputs/analysis/{filename}\n",
                ]
            )
            shown = data.head(15).copy()
            for c in shown.columns:
                if any(
                    t in str(c) for t in ["比例", "占比", "覆盖率", "环比", "95%"]
                ) and pd.api.types.is_numeric_dtype(shown[c]):
                    shown[c] = shown[c].map(lambda v: "—" if pd.isna(v) else f"{v:.2%}")
            extra.append(
                "<h3>"
                + html.escape(part["title"])
                + "</h3><p>"
                + html.escape(part["question"])
                + "</p><p>"
                + html.escape(part["note"])
                + '</p><div class="scroll">'
                + shown.to_html(index=False, escape=True, border=0)
                + '</div><p><a href="analysis/'
                + filename
                + '">下载完整数据</a></p>'
            )
        sections[n - 1] = sections[n - 1].removesuffix("</section>") + "".join(extra) + "</section>"
    (ROOT / "evaluation/deep_analysis_inventory.json").write_text(
        json.dumps(inventory, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    report.append(
        "## 结论边界\n\n评价是订单级，不将多品类/多商家整单差评强制归责。未控制混杂，不判定因果。缺少成本、库存流水、取消原因、客服对话，不计算真实利润或认定问题责任。复购仅为当前观察窗口；需扣除无完整30天观察期群体。\n"
    )
    (ROOT / "outputs/comprehensive_analysis.md").write_text("\n".join(report), encoding="utf-8")
    nav = "".join(f'<a href="#m{n}">{n:02d} {html.escape(module)}</a>' for n, module in enumerate(MODULES, 1))
    page = (
        """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>电商经营与客户体验综合分析</title><style>body{margin:0;background:#f2f5f9;color:#203d50;font:15px/1.8 system-ui,"Microsoft YaHei",sans-serif}nav{position:fixed;inset:0 auto 0 0;width:240px;background:#112b3b;padding:24px;overflow:auto;color:white}nav a{display:block;color:#e4f2f6;text-decoration:none;padding:10px 0}main{margin-left:260px;padding:32px;max-width:1450px}section{padding:24px;background:white;border:1px solid #dde5ee;border-radius:12px;margin:22px 0;scroll-margin-top:15px}.scroll{overflow:auto}table{border-collapse:collapse;font-size:13px;width:100%}th,td{padding:9px;border-bottom:1px solid #e5ecf2;white-space:nowrap}th{background:#eff4f7}a{color:#08776d}.notice{background:#fff5df;padding:16px}@media(max-width:750px){nav{position:static;width:auto}main{margin:0;padding:16px}}</style><nav><h2>Olist 综合分析</h2>"""
        + nav
        + """</nav><main><h1>电商经营与客户体验</h1><p>10个方向 · 全量历史数据 · 统计与证据先行</p><p><a href="http://127.0.0.1:8501">进入可筛选的本地交互应用 →</a></p><div class="notice">本页是全量数据的静态快照；交互应用支持日期、客户州、品类与样本量筛选。评论主题与大模型尚未接入。表格保留原始字段名，百分比列已格式化。</div>"""
        + "".join(sections)
        + """<section><h2>结论边界</h2><p>观察性关联不能直接认定因果。没有完整成本、库存、退款流水和取消原因。单一品类与单商家限制仅降低归责歧义，不代表责任已经成立。月度按购买队列的最终结果统计，末期月份可能不完整。</p></section></main></html>"""
    )
    (ROOT / "outputs/comprehensive_analysis.html").write_text(page, encoding="utf-8")
    (ROOT / "outputs/comprehensive_summary.json").write_text(
        json.dumps(
            {"summary": summary(o), "customer_repeat": repeat, "diagnostics": tables["综合诊断"].to_dict("records")},
            ensure_ascii=False,
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )
    print("Exported 10-module comprehensive report and 10 CSV tables.")

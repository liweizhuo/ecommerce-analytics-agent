"""证据裁剪与确定性降级展示，不承担 LLM 调查决策。

正常回答由模型组织。只有模型不可用或答案未通过来源检查时才使用事实展示；这里不推断因果，
不补造缺失指标。模型上下文可裁剪行数，完整查询结果始终保留在 evidence 中供页面查看。
"""

import copy
import re


def compact(data, limit=25):
    if not isinstance(data, dict):
        return data
    if data.get("kind") in ["period_check", "period_comparison", "change_contributions", "seller_group_profile"]:
        result = copy.deepcopy(data)
        result.pop("data_contract", None)
        for row in result.get("rows", []):
            row.pop("direction", None)
            row.pop("change_status", None)
        if "period_check" in result:
            check = result["period_check"]
            result["period_check"] = {
                k: v
                for k, v in check.items()
                if k in ["scope_filters", "rows", "issues", "comparison_allowed", "observed_dates"]
            }
        result.pop("rules", None)
        result.pop("assessment", None)
        return result
    out = {k: v for k, v in data.items() if k not in ["rows", "categories", "full_text", "sql", "data_contract"]}
    if "sql" in data:
        out.setdefault("kind", "sql")
    if "rows" in data:
        out["row_count"] = len(data["rows"])
        out["rows"] = []
        for row in (
            data["rows"]
            if data.get("kind") in ["period_check", "period_comparison"] or data.get("intent") == "ranking"
            else data["rows"][:limit]
        ):
            selected = row
            out["rows"].append(selected or row)
        out["preview_row_count"] = len(out["rows"])
        out["has_more_rows"] = len(out["rows"]) < len(data["rows"])
    return out


def grounded_fallback(evidence, question=""):
    if not evidence:
        return "本轮尚未获得可核对的数据，请先查询当前范围的数据后再继续分析。"
    contributions = {
        eid: data
        for eid, data in evidence.items()
        if data.get("kind") == "change_contributions" and data.get("available")
    }
    if len(contributions) > 1:
        labels = {
            "state": "地区（州）",
            "city": "城市",
            "customer_type": "买家结构",
            "product": "商品",
            "seller": "商家",
        }
        sections = []
        for eid, data in contributions.items():
            sections.append(
                "**"
                + labels.get(data["dimension"], data["dimension"])
                + "贡献**\n"
                + grounded_fallback({eid: data}, question)
            )
        return "\n\n".join(sections)
    for eid, data in reversed(list(evidence.items())):
        if data.get("kind") == "seller_group_profile":
            from seller_performance import render_group_performance

            return render_group_performance(data, eid)
        if data.get("kind") == "change_contributions" and data.get("available"):
            total = data["reconciliation"]
            unit = "单" if data["metric"] == "orders" else "BRL"

            def fmt(value, sign=False):
                return format(value, ("+" if sign else "") + ",.0f" if unit == "单" else ("+" if sign else "") + ",.2f")

            lines = [
                f"本期 {fmt(total['current'])}{unit}，对比期 {fmt(total['reference'])}{unit}，变化 {fmt(total['delta'], True)}{unit}。"
            ]
            for row in data.get("factors", {}).get("rows", []):
                lines.append(f"- {row['factor']}变化的核算贡献：{row['contribution']:+,.2f}{unit}。")
            for row in [r for r in data["rows"] if r["delta"] > 0 and r["group"] != "其余对象（合计）"][:3]:
                lines.append(f"- {row['group']}：增加 {fmt(row['delta'])}{unit}。")
            lines.append("贡献合计已对账；以上说明增量构成，不直接证明促销、上架或流量等原因。")
            return "\n".join(lines) + f"\n[{eid}]"
        if data.get("kind") in ["period_check", "period_comparison"]:
            check = data if data["kind"] == "period_check" else data["period_check"]
            lines = []
            if not check["comparison_allowed"]:
                lines.append("两期数据覆盖不可比，不能据此判断完整期间的经营增长或原因。")
                for row in check["rows"]:
                    lines.append(
                        f"- 实际覆盖 {row.get('actual_start', row['start'])} 至 {row.get('actual_end', row['end'])}：已记录 {row['orders']} 单。"
                    )
                for message in dict.fromkeys(x["message"] for x in check["issues"] if x["severity"] == "block"):
                    lines.append("- " + message)
                lines.append("建议改用两期相同且数据覆盖充分的月份，再核查变化及原因。")
            elif data["kind"] == "period_comparison":
                labels = {
                    "orders": ("订单数", "单"),
                    "delivered_item_value": ("已送达商品金额", "BRL"),
                    "late_rate": ("延迟率", ""),
                }
                if any(word in question for word in ["为什么", "原因"]):
                    labels.update(
                        delivered_buyers=("已送达买家数", "人"),
                        transacting_sellers=("有成交商家", "家"),
                        transacted_products=("有成交商品", "个"),
                    )
                for row in data["rows"]:
                    if row["metric"] not in labels:
                        continue
                    label, unit = labels[row["metric"]]

                    def fmt(v):
                        return (
                            "未知"
                            if v is None
                            else f"{v:.2%}"
                            if row["unit"] == "ratio"
                            else f"{v:,.2f}"
                            if row["unit"] == "BRL"
                            else str(v)
                        )

                    change = ""
                    if row.get("relative_change") is not None:
                        change = f"，变化 {row['relative_change']:+.2%}"
                    lines.append(
                        f"- {label}：本期 {fmt(row['current'])}{unit}，对比期 {fmt(row['reference'])}{unit}{change}。"
                    )
                if any(word in question for word in ["为什么", "原因"]):
                    lines.append(
                        "上述是已核实的变化线索；新老客、商品及商家的增量贡献还需分组验证，暂不将同步增长直接当成原因。"
                    )
                if any(x["code"].startswith("sparse_") for x in check["issues"]):
                    lines.append("样本较少，以上仅为事实比较，不足以判断稳定趋势或原因。")
            else:
                lines.append("期间检查已完成；尚未查询完整经营指标。")
                for row in check["rows"]:
                    lines.append(f"- {row['start']} 至 {row['end']}：{row['orders']} 单。")
            return "\n".join(lines) + f"\n[{eid}]"
        if data.get("source") == "Hugging Face public MCP":
            text = "\n".join(r.get("text", "") for r in data.get("rows", []))
            links = list(
                dict.fromkeys(re.findall(r"https://(?:huggingface\.co|hf\.co)/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", text))
            )
            if links:
                return (
                    "已检索到以下公开资源，尚未完成适用性判断：\n"
                    + "\n".join("- [" + url.rsplit("/", 1)[-1] + "](" + url + ")" for url in links[:5])
                    + f"\n[{eid}]"
                )
        rows = data.get("rows") or []
        if data.get("intent") == "ranking" and rows:
            first = rows[0]
            lines = ["本次排名首位为 " + str(first.get("group", "该对象")) + "。"]
            for label, key in [("订单数", "orders"), ("低评分订单", "low_orders"), ("延迟订单", "late_orders")]:
                if first.get(key) is not None:
                    lines.append(f"- {label}：{first[key]:,} 单。")
            return "\n".join(lines) + f"\n[{eid}]"
        if data.get("intent") == "delivery":
            row = next((x for x in rows if x.get("阶段") == "下单 → 送达"), None)
            if row:
                return f"该商家的送达中位数为{row['中位数（天）']:.2f}天，P90为{row['P90（天）']:.2f}天，基于{row['有效订单']}单有效记录。[{eid}]"
        if data.get("intent") == "summary" and rows:
            r = rows[0]
            if "订单" in question and any(x in question for x in ["总数", "多少单", "订单量"]):
                return f"当前范围共{r['orders']}单。[{eid}]"
            if r.get("low_rate") is not None:
                return f"本轮范围共{r['orders']}单，低评分{r['low_orders']}单，占有效评价的{r['low_rate']:.2%}。[{eid}]"
    return "查询结果已保留，请查看数据依据。" + "".join("[" + k + "]" for k in evidence)


def blocked_period_answer(evidence):
    """保留兼容入口；期间差异由原始证据说明，不再覆盖模型的整篇分析。"""
    return None

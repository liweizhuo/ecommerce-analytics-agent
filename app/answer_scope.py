"""Short, evidence-derived accounting scope for business answer introductions."""

from analytics import category_name


def scope_intro(evidence):
    for data in reversed(list(evidence.values())):
        kind = data.get("kind")
        if kind not in ["period_check", "period_comparison", "change_contributions"]:
            scope = data.get("scope") or {}
            if data.get("intent") in ["summary", "trend"] and scope.get("start") and scope.get("end"):
                category = scope.get("category", "全部")
                subject = "全部品类" if category == "全部" else category_name(category) + "品类"
                return (
                    "按"
                    + subject
                    + " "
                    + scope["start"]
                    + "至"
                    + scope["end"]
                    + "的现有记录统计（按下单日期归属）；订单含全部状态，商品金额仅计已送达、不含运费，单位BRL。"
                )
            continue
        check = data if kind == "period_check" else data.get("period_check", {})
        periods = {p.get("period"): p for p in check.get("rows", [])}
        if not {"current", "reference"} <= set(periods):
            continue
        observed = check.get("observed_dates", {})

        def window(p):
            start = p.get("actual_start") or max(p.get("start", ""), observed.get("start", ""))
            end = p.get("actual_end") or min(p.get("end", "9999"), observed.get("end", "9999"))
            return start + "至" + end if start and end and start <= end else None

        current = window(periods["current"])
        reference = window(periods["reference"])
        if not current or not reference:
            return ""
        filters = check.get("scope_filters", data.get("scope_filters", {}))
        category = filters.get("category", "全部")
        subject = "全部品类" if category == "全部" else category_name(category) + "品类"
        if filters.get("state", "全部") != "全部":
            subject += "、客户州" + filters["state"]
        if filters.get("seller_id"):
            subject += "、当前商家"
        intro = "按" + subject + "现有记录，比较" + current + "与" + reference + "（按下单日期归属）。"
        if kind == "change_contributions":
            if data.get("metric") == "orders":
                intro += "订单及观察买家均按全部订单状态统计；因素贡献是核算分配，不是实际新增订单条数。"
            else:
                intro += "金额按已送达订单的商品明细统计，单位BRL，不含运费；因素贡献是金额变化的核算分配。"
            if data.get("dimension") == "customer_type":
                intro += "首次观察买家不等于生命周期新客。"
        elif kind == "period_comparison":
            intro += "订单数含全部状态；商品金额和买家仅计已送达订单，金额为BRL、不含运费。"
        else:
            intro += "订单数含全部状态。"
        return intro
    return ""


def with_scope(answer, evidence):
    intro = scope_intro(evidence)
    # Clarify the population being compared without replacing the model's analysis.
    limited = any(
        (data if data.get("kind") == "period_check" else data.get("period_check", {})).get("comparison_allowed")
        is False
        for data in evidence.values()
    )
    note = "以下比较仅指所选期间的已记录数据；期间覆盖不同，不代表完整同口径期间的增长或下降。"
    if limited and note not in answer:
        answer = note + "\n\n" + answer
    if not intro or answer.startswith(intro):
        return answer
    return intro + "\n\n" + answer

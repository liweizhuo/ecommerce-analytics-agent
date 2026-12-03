"""Render accounting facts from validated artifacts without model arithmetic."""


def render_report(evidence, status="completed"):
    items = [(eid, d) for eid, d in evidence.items() if d.get("kind") == "change_contributions" and d.get("available")]
    if not items:
        return "调查尚未取得可用的贡献证据。"
    first = items[0][1]
    total = first["reconciliation"]
    unit = "单" if first["metric"] == "orders" else " BRL"

    def fmt(v, signed=False):
        return format(v, ("+" if signed else "") + (",.0f" if first["metric"] == "orders" else ",.2f")) + unit

    lines = [
        f"本期 {fmt(total['current'])}，对比期 {fmt(total['reference'])}，变化 {fmt(total['delta'], True)}。",
        "",
        "**变化来自哪里**",
    ]
    labels = {"state": "地区（州）", "city": "城市", "customer_type": "买家结构", "product": "商品", "seller": "商家"}
    for eid, data in items:
        rows = [r for r in data["rows"] if r["group"] != "其余对象（合计）" and r["delta"] != 0]
        selected = (
            sorted([r for r in rows if r["delta"] > 0], key=lambda r: -r["delta"])[:3]
            + sorted([r for r in rows if r["delta"] < 0], key=lambda r: r["delta"])[:3]
        )
        lines.append("")
        lines.append("**" + labels.get(data["dimension"], data["dimension"]) + "**")
        if not selected:
            lines.append("- 该维度未观察到净变化。")
        for row in selected:
            lines.append(
                f"- {row['group']}：本期 {fmt(row['current'])}，对比期 {fmt(row['reference'])}，贡献 {fmt(row['delta'], True)}。"
            )
        lines.append("[" + eid + "]")
    factors = first.get("factors", {})
    if factors.get("available"):
        lines.extend(["", "**指标因素拆解**"])
        for row in factors["rows"]:
            lines.append(f"- {row['factor']}变化的核算贡献：{row['contribution']:+,.2f}{unit}。")
        lines.append("[" + items[0][0] + "]")
    lines.extend(
        [
            "",
            "各维度分别对账至总变化，维度之间不能相加。完整正负贡献见数据依据。",
            "",
            "**接下来查什么**",
            "以上为当前已取得的构成证据。要解释变化的业务动因，还需验证相关地区、商品或买家结构的时间趋势，并结合实际营销、流量或供给记录；现有数据不能直接证明这些外部原因。",
        ]
    )
    if status != "completed":
        lines.append("调查尚未完成，以上仅为已取得的部分事实。")
    return "\n".join(lines)

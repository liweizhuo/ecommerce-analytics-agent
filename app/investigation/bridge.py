from prompts.synthesis import REVIEW_SYSTEM, SYNTHESIS_SYSTEM

from .contracts import CAPABILITIES, EVIDENCE, ROLES
from .handoff import model_handoff


def delegation_tool():
    node = {
        "type": "object",
        "properties": {
            "id": {"type": "string"},
            "agent": {"type": "string", "enum": list(ROLES)},
            "objective": {"type": "string"},
            "window": {
                "type": "object",
                "properties": {"start": {"type": "string"}, "end": {"type": "string"}},
                "required": ["start", "end"],
                "additionalProperties": False,
            },
            "depends_on": {"type": "array", "items": {"type": "string"}},
            "capabilities": {"type": "array", "items": {"type": "string", "enum": list(CAPABILITIES)}},
            "evidence": {"type": "array", "items": {"type": "string", "enum": sorted(EVIDENCE)}},
            "when": {
                "type": "object",
                "properties": {
                    "node": {"type": "string"},
                    "artifact_kind": {"type": "string", "enum": sorted(EVIDENCE)},
                    "path": {"type": "array", "items": {"anyOf": [{"type": "string"}, {"type": "integer"}]}},
                    "operator": {"type": "string", "enum": ["gt", "gte", "lt", "lte", "eq", "neq"]},
                    "value": {"anyOf": [{"type": "string"}, {"type": "number"}, {"type": "boolean"}, {"type": "null"}]},
                },
                "required": ["node", "artifact_kind"],
                "additionalProperties": False,
            },
        },
        "required": ["id", "agent", "objective", "depends_on", "capabilities", "evidence"],
        "additionalProperties": False,
    }
    periods = {
        "type": "object",
        "properties": {
            key: {"type": "string"} for key in ["current_start", "current_end", "reference_start", "reference_end"]
        },
        "required": ["current_start", "current_end", "reference_start", "reference_end"],
        "additionalProperties": False,
    }
    return {
        "type": "function",
        "function": {
            "name": "delegate_investigation",
            "description": "跨业务域诊断：按实际能力拆任务、依赖与交付；独立任务并行、依赖任务顺序；数据缺口显式返回。",
            "parameters": {
                "type": "object",
                "properties": {
                    "nodes": {"type": "array", "items": node, "minItems": 1, "maxItems": 6},
                    "periods": periods,
                },
                "required": ["nodes"],
                "additionalProperties": False,
            },
        },
    }


def render_investigation(outcome, source_map):
    lines = []
    for node in outcome["plan"]["nodes"]:
        result = outcome["nodes"].get(node["id"], {})
        status = result.get("status")
        if status == "skipped_condition":
            continue
        window = node.get("window")
        if not window:
            scopes = [a.get("execution_scope", a.get("scope", {})) for a in result.get("artifacts", {}).values()]
            if scopes and all(x == scopes[0] for x in scopes) and scopes[0].get("start") and scopes[0].get("end"):
                window = scopes[0]
        heading = {
            "operations": "经营变化",
            "supply": "商品与商家",
            "customers": "客户变化",
            "fulfillment": "履约表现",
            "reviews": "评论诉求",
        }[node["agent"]]
        if window:
            heading += " · " + window["start"] + " 至 " + window["end"]
        lines.extend(["", "**" + heading + "**"])
        completion = result.get("completion")
        if completion:
            summary = completion["summary"]
            for ref in completion["artifact_ids"]:
                global_ref = ref if ref in source_map else node["id"] + "/" + ref
                summary = summary.replace("[" + ref + "]", "[" + source_map[global_ref] + "]")
            citations = "".join(
                "[" + source_map[ref if ref in source_map else node["id"] + "/" + ref] + "]"
                for ref in completion["artifact_ids"]
            )
            if node["agent"] == "fulfillment":
                stages = [
                    (ref, a["result"])
                    for ref, a in result.get("artifacts", {}).items()
                    if a["result"].get("intent") == "delivery"
                ]
                if stages:
                    stage_lines = []
                    for _, data in stages:
                        for row in data.get("rows", []):
                            if all(key in row for key in ["阶段", "有效订单", "中位数（天）", "P90（天）"]):
                                stage_lines.append(
                                    "- "
                                    + str(row["阶段"])
                                    + "：有效 "
                                    + str(row["有效订单"])
                                    + " 单，中位数 "
                                    + (
                                        format(row["中位数（天）"], ".2f")
                                        if row["中位数（天）"] is not None
                                        else "未知"
                                    )
                                    + " 天，P90 "
                                    + (format(row["P90（天）"], ".2f") if row["P90（天）"] is not None else "未知")
                                    + " 天。"
                                )
                    summary = "\n".join(stage_lines)
            elif node["agent"] == "reviews":
                counts = [
                    a["result"]["sample_count"]
                    for a in result.get("artifacts", {}).values()
                    if "sample_count" in a["result"]
                ]
                if counts:
                    summary = "已查看 " + str(counts[-1]) + " 条评论样本，具体诉求如下。"
            lines.append(summary + " " + citations)
            for finding in completion.get("sample_findings", []):
                ref = finding["artifact_id"]
                global_ref = ref if ref in source_map else node["id"] + "/" + ref
                lines.append(
                    "- "
                    + finding["issue"]
                    + ("：" + finding["translation"] if finding.get("translation") else "")
                    + "（样本 "
                    + finding["comment_ref"]
                    + "）["
                    + source_map[global_ref]
                    + "]"
                )
            # Node-local questions remain in task records; the coordinator resolves them globally.
        else:
            if result.get("artifacts"):
                summary = factual_node_summary(result, list(result["artifacts"]))
                for ref in result["artifacts"]:
                    summary = summary.replace("[" + ref + "]", "[" + source_map[node["id"] + "/" + ref] + "]")
                lines.append(summary)
            else:
                lines.append("这项调查尚缺必要数据。")
            refs = [source_map[node["id"] + "/" + ref] for ref in result.get("artifacts", {})]
            if refs:
                lines.append("".join("[" + ref + "]" for ref in refs))
    if outcome["gaps"]:
        lines.extend(["", "**需要补充**"])
        for gap in outcome["gaps"]:
            lines.append("- " + gap.get("gap", "尚未具备所需能力"))
    return "\n".join(lines).strip()


def answer_evidence(response):
    import copy

    evidence = copy.deepcopy(response.get("evidence", {}))
    for ref, findings in response.get("sample_findings_by_source", {}).items():
        if ref in evidence:
            evidence[ref]["verified_sample_findings"] = findings
    return evidence


def sample_sources(outcome, source_map):
    output = {}
    for node in outcome["plan"]["nodes"]:
        result = outcome["nodes"].get(node["id"], {})
        for finding in (result.get("completion") or {}).get("sample_findings", []):
            ref = finding["artifact_id"]
            global_ref = ref if ref in source_map else node["id"] + "/" + ref
            output.setdefault(source_map[global_ref], []).append(finding)
    return output


REVIEW_LABELS = {
    "product_quality": "商品质量不满",
    "service_contact": "客服沟通问题",
    "not_received": "未收到商品",
    "overdue_delivery": "超过承诺日期仍未送达",
    "stock_notice": "缺货信息告知不及时",
    "shipping_info": "发货信息问题",
    "other": "其他样本诉求",
}


def validate_composition(outcome, evidence, source_map, selection):
    if not isinstance(selection, dict) or set(selection) != {"evidence_refs", "review_topics", "next_capabilities"}:
        raise ValueError("综合结果只接受证据选择、样本分类与下一步能力。")
    refs = selection["evidence_refs"]
    if not isinstance(refs, list) or not refs or not all(isinstance(ref, str) and ref in evidence for ref in refs):
        raise ValueError("综合引用不存在。")
    for node in outcome["plan"]["nodes"]:
        result = outcome["nodes"].get(node["id"], {})
        if result.get("status") == "completed" and result.get("artifacts"):
            actual = {source_map[node["id"] + "/" + ref] for ref in result["artifacts"]}
            if not actual & set(refs):
                raise ValueError("不能遗漏用户所需且已完成的业务证据。")
    topics = selection["review_topics"]
    if not isinstance(topics, list):
        raise ValueError("样本分类需数组。")
    expected = {
        (ref, row["ref"])
        for ref in refs
        if "sample_count" in evidence[ref]
        for row in evidence[ref].get("rows", [])
        if "ref" in row
    }
    seen = set()
    merged = {}
    for item in topics:
        if not isinstance(item, dict) or set(item) != {"evidence_ref", "comment_ref", "categories"}:
            raise ValueError("样本分类需来源、评论编号和类别。")
        pair = (item["evidence_ref"], item["comment_ref"])
        if pair not in expected:
            raise ValueError("样本引用不存在，可选：" + ",".join(ref + "/" + row for ref, row in sorted(expected)))
        if (
            not isinstance(item["categories"], list)
            or not item["categories"]
            or not all(c in REVIEW_LABELS for c in item["categories"])
        ):
            raise ValueError("请选择已定义的业务诉求类别。")
        seen.add(pair)
        merged.setdefault(pair, [])
        for category in item["categories"]:
            if category not in merged[pair]:
                merged[pair].append(category)
    if seen != expected:
        raise ValueError("必须覆盖实际提供的评论样本，不能隐藏非物流诉求。")
    from .contracts import CAPABILITIES

    if not isinstance(selection["next_capabilities"], list) or not all(
        c in CAPABILITIES for c in selection["next_capabilities"]
    ):
        raise ValueError("后续能力必须存在于实际能力目录。")
    normalized = dict(selection)
    normalized["review_topics"] = [
        {"evidence_ref": ref, "comment_ref": row, "categories": categories} for (ref, row), categories in merged.items()
    ]
    return normalized


def factual_node_summary(result, refs):
    from agent_runtime.report import render_report
    from seller_performance import render_performance

    from .contracts import evidence_kind

    sources = {ref: result["artifacts"][ref]["result"] for ref in refs}
    if any(evidence_kind(data) == "change_contributions" for data in sources.values()):
        return render_report(sources)
    if any(evidence_kind(data) == "seller_profile" for data in sources.values()):
        return render_performance(sources)
    lines = []
    labels = {
        "orders": "订单数",
        "delivered_orders": "已送达订单数",
        "delivered_item_value": "已送达商品金额（BRL）",
        "buyers": "观察买家数",
        "group": "对象",
        "low_rate": "低评分率",
        "late_rate": "延迟率",
        "products": "成交商品数",
    }
    for ref, data in sources.items():
        rows = data.get("rows", [])
        if not rows:
            continue
        if evidence_kind(data) == "period_comparison":
            from unified_agent import grounded_fallback

            lines.append(grounded_fallback({ref: data}))
            continue
        keys = list(rows[0])
        if data.get("intent") == "summary":
            keys = [
                k
                for k in ["orders", "delivered_orders", "delivered_item_value", "low_rate", "late_rate"]
                if k in rows[0]
            ]

        def cell(value, key):
            if value is None:
                return "未知"
            if isinstance(value, float):
                return f"{value:.2%}" if key.endswith("_rate") or key == "share" else f"{value:,.2f}"
            return str(value).replace("|", "／").replace("\n", " ")

        lines.append("| " + " | ".join(labels.get(k, k) for k in keys) + " |")
        lines.append("| " + " | ".join("---" for _ in keys) + " |")
        for row in rows[:20]:
            lines.append("| " + " | ".join(cell(row.get(k), k) for k in keys) + " |")
        if len(rows) > 20:
            lines.append("此处展示前20行，完整查询结果见数据依据。")
    return "\n".join(lines) or "已取得所需数据，详见数据依据。"


def compose_from_evidence(outcome, evidence, source_map, selection):
    import copy

    selected = copy.deepcopy(outcome)
    chosen = set(selection["evidence_refs"])
    topics = {(x["evidence_ref"], x["comment_ref"]): x["categories"] for x in selection["review_topics"]}
    for node in selected["plan"]["nodes"]:
        result = selected["nodes"].get(node["id"], {})
        completion = result.get("completion")
        if not completion:
            continue
        own = [ref for ref in result.get("artifacts", {}) if source_map[node["id"] + "/" + ref] in chosen]
        if node["agent"] != "reviews":
            completion["summary"] = factual_node_summary(result, own)
        if node["agent"] == "reviews":
            findings = []
            for ref in own:
                global_ref = source_map[node["id"] + "/" + ref]
                for row in result["artifacts"][ref]["result"].get("rows", []):
                    categories = topics.get((global_ref, row.get("ref")), ["other"])
                    findings.append(
                        {
                            "artifact_id": ref,
                            "comment_ref": row.get("ref", ""),
                            "issue": "、".join(REVIEW_LABELS[c] for c in categories),
                            "translation": "",
                        }
                    )
            completion["sample_findings"] = findings
    report = render_investigation(selected, source_map)
    if any(node["agent"] == "fulfillment" for node in outcome["plan"]["nodes"]) and selection["review_topics"]:
        categories = {c for item in selection["review_topics"] for c in item["categories"]}
        notes = []
        if categories & {"not_received", "overdue_delivery", "stock_notice", "shipping_info"}:
            notes.append("样本中有交付或发货信息相关诉求。")
        if categories & {"product_quality", "service_contact"}:
            notes.append("也出现商品质量或客服沟通诉求，不能全部归为物流问题。")
        report += "\n\n**综合判断**\n" + "".join(notes) + "这些是本次样本的模型分类，不是全量投诉统计或因果结论。"
    return report


async def review_narrative(answer, sources, client, job):
    import asyncio
    import json

    prompt = REVIEW_SYSTEM
    message = (
        await asyncio.to_thread(
            client.call,
            [
                {"role": "system", "content": prompt},
                {
                    "role": "user",
                    "content": json.dumps(
                        {"draft": answer, "evidence": sources}, ensure_ascii=False, separators=(",", ":")
                    ),
                },
            ],
            job,
            "answer",
            None,
            auto_tools=True,
        )
    )["choices"][0]["message"]
    revised = str(message.get("content") or "").strip()
    if not revised:
        raise ValueError("业务审校未返回回答。")
    return revised


async def synthesize(outcome, source_map, evidence, question, scope, client, job, *, review=False):
    """从原始证据生成自由回答，来源校验失败时最多定向修复一次。

    业务审校是显式可选项；默认不再先生成、再改写、再生成，避免一题隐式消耗四次模型调用。
    所有派生数值由代码计算并保留来源，未知因果仍允许作为清楚标记的假设表达。
    """
    import asyncio
    import json
    import re

    from answer_repair import repair_answer
    from llm_runtime import BudgetError, GuardedClient, ModelError

    if isinstance(client, GuardedClient):
        client = GuardedClient(
            client.settings,
            dict(client.policy, answer_output_tokens=client.policy.get("summary_output_tokens", 3000)),
            client.store,
            client.transport,
        )
    from .derived import period_differences

    derived = period_differences(evidence)
    if derived:
        evidence["T" + str(max([int(k[1:]) for k in evidence if k.startswith("T") and k[1:].isdigit()] + [0]) + 1)] = (
            derived
        )
    extra = sample_sources(outcome, source_map)
    sources = answer_evidence({"evidence": evidence, "sample_findings_by_source": extra})
    from assistant_reporting import compact

    model_sources = {ref: compact(value) for ref, value in sources.items()}
    for ref, value in model_sources.items():
        value.pop("data_contract", None)
        if len(sources[ref].get("rows", [])) > 25:
            value["total_result_rows"] = len(sources[ref]["rows"])
            value["rows"] = value["rows"][:25]
            value["model_rows_shown"] = 25
    from data_contracts import evidence_context

    prompt = SYNTHESIS_SYSTEM
    context = {
        "question": question,
        "scope": scope,
        "periods": outcome["plan"].get("periods"),
        "evidence": model_sources,
        "evidence_context": evidence_context(sources),
        "tasks": [
            {
                "objective": n["objective"],
                "window": n.get("window"),
                "status": outcome["nodes"].get(n["id"], {}).get("status"),
                "handoff": model_handoff(outcome["nodes"].get(n["id"], {}).get("handoff", {}), source_map),
            }
            for n in outcome["plan"]["nodes"]
        ],
        "gaps": outcome["gaps"],
    }
    error = None
    for _ in range(2):
        message = (
            await asyncio.to_thread(
                client.call,
                [
                    {"role": "system", "content": prompt},
                    {"role": "user", "content": json.dumps(context, ensure_ascii=False, separators=(",", ":"))},
                ],
                job,
                "answer",
                None,
                auto_tools=True,
            )
        )["choices"][0]["message"]
        try:
            answer = str(message.get("content") or "").strip()
            if not answer:
                raise ValueError("综合阶段未返回回答。")
            review_note = "disabled" if not review else None
            if review:
                try:
                    answer = await review_narrative(answer, model_sources, client, job)
                except (BudgetError, ModelError) as exc:
                    review_note = str(exc)
            answer = re.sub(
                r"\[(T\d+(?:[,，、 ]+T\d+)+)\]",
                lambda m: "".join("[" + ref + "]" for ref in re.findall(r"T\d+", m.group(1))),
                answer,
            )
            repaired = await repair_answer(answer, sources, question, client, job)
            answer = repaired.answer
            return (
                answer,
                extra,
                {
                    "mode": "grounded_narrative",
                    "business_review": review_note is None,
                    "review_note": review_note,
                    "evidence_refs": list(evidence),
                    "answer_quality": repaired.metadata(),
                },
            )
        except ValueError as exc:
            error = exc
            context["previous_answer"] = answer
            context["validation_feedback"] = (
                str(exc)
                + "。只修正上次回答中无依据的信息，使用原始值或derived_period_comparison可复算变化，不从记忆猜订单数或变化率。保留有效分析，自由组织回答。"
            )
    error.draft_answer = answer
    raise error

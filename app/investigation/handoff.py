"""专业 Agent 统一交付：来源只取实际成果，假设与发现分开，不认证因果成立。"""

import copy
from functools import wraps

from .contracts import ROLES

FOLLOWUP_SCHEMA = {
    "type": "array",
    "description": "仅当实际发现值得补查时提出具体任务，不为缺失的外部数据重复查询。source_ids取已查询的结果编号。",
    "items": {
        "type": "object",
        "properties": {
            "agent": {"type": "string", "enum": list(ROLES)},
            "objective": {"type": "string"},
            "capabilities": {"type": "array", "items": {"type": "string"}},
            "evidence": {"type": "array", "items": {"type": "string"}},
            "reason": {"type": "string"},
            "source_ids": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["agent", "objective", "capabilities", "evidence", "reason", "source_ids"],
        "additionalProperties": False,
    },
}


def build_handoff(node, result, upstream=None):
    completion = result.get("completion") or {}
    artifacts = result.get("artifacts", {})
    sources = {key: key for key in (upstream or {})}
    sources.update({key: node["id"] + "/" + key for key in artifacts})
    refs = [
        sources[ref]
        for ref in completion.get("artifact_ids", [])
        if ref in sources and (ref in artifacts or ref in completion.get("validated_dependency_ids", []))
    ]
    refs = list(dict.fromkeys(refs))
    summary = completion.get("summary", "")
    findings = [{"text": summary, "source_ids": refs}] if refs and summary else []
    hypotheses = [
        {"text": text, "status": "hypothesis", "source_ids": refs}
        for text in completion.get("hypotheses", [])
        if isinstance(text, str) and text.strip() and refs
    ]
    proposals = copy.deepcopy(completion.get("suggested_followups", []))
    if not isinstance(proposals, list):
        proposals = []
    for proposal in proposals:
        if isinstance(proposal, dict) and isinstance(proposal.get("source_ids"), list):
            proposal["source_ids"] = [
                sources.get(ref, ref) if isinstance(ref, str) else "" for ref in proposal["source_ids"]
            ]
    return {
        "version": "specialist-handoff-v1",
        "agent": node["agent"],
        "objective": node["objective"],
        "status": result["status"],
        "scope": copy.deepcopy(result.get("task", {}).get("scope")),
        "seller_id": result.get("task", {}).get("seller_id", ""),
        "source_ids": refs,
        "findings": findings,
        "hypotheses": hypotheses,
        "gaps": copy.deepcopy(result.get("gaps", [])),
        "open_questions": copy.deepcopy(completion.get("open_questions", [])),
        "suggested_followups": proposals if refs else [],
        "validation_warnings": copy.deepcopy(completion.get("summary_validation_warnings", [])),
    }


def model_handoff(handoff, source_map):
    """只把实际来源映射为最终回答编号，不把未知来源分配给任意证据。"""
    result = copy.deepcopy(handoff)

    def visit(value):
        if isinstance(value, dict):
            for key, item in value.items():
                if key == "source_ids" and isinstance(item, list):
                    value[key] = [source_map[ref] for ref in item if ref in source_map]
                else:
                    visit(item)
        elif isinstance(value, list):
            for item in value:
                visit(item)

    visit(result)
    for field in ("findings", "hypotheses", "suggested_followups"):
        if field in result:
            result[field] = [item for item in result[field] if isinstance(item, dict) and item.get("source_ids")]
    return result


def specialist_handoff(function):
    """所有业务 Worker 返回同一交付结构，包括能力不足和失败路径。"""

    @wraps(function)
    async def wrapped(task, **kwargs):
        result = await function(task, **kwargs)
        result["handoff"] = build_handoff(task["node"], result, kwargs.get("upstream"))
        kwargs["store"].save(result)
        return result

    return wrapped

import copy
import json
import re

from llm_runtime import ROOT

REGISTRY = json.loads((ROOT / "configs/agent_capabilities.json").read_text(encoding="utf-8"))
ROLES = REGISTRY["roles"]
CAPABILITIES = REGISTRY["capabilities"]
EVIDENCE = {
    "summary",
    "ranking",
    "trend",
    "status",
    "delivery",
    "ratings",
    "repeat",
    "payment",
    "sql",
    "comments",
    "period_check",
    "period_comparison",
    "change_contributions",
    "seller_profile",
    "seller_peers",
    "seller_group_profile",
}


def capability_catalog():
    return [
        {
            "agent": key,
            "name": role["name"],
            "available_capabilities": role["capabilities"],
            "limits": role["limits"],
            "outputs": {
                c: CAPABILITIES[c].get("evidence", CAPABILITIES[c].get("outputs", []))
                for c in role["capabilities"]
                if "evidence" in CAPABILITIES[c] or "outputs" in CAPABILITIES[c]
            },
        }
        for key, role in ROLES.items()
    ]


def validate_plan(arguments):
    if not isinstance(arguments, dict) or set(arguments) - {"nodes", "periods"}:
        raise ValueError("调查计划仅接受nodes和可选periods。")
    nodes = copy.deepcopy(arguments.get("nodes"))
    if not isinstance(nodes, list) or not 1 <= len(nodes) <= 6:
        raise ValueError("一次调查需要1至6个具体任务。")
    ids = []
    for node in nodes:
        required = {"id", "agent", "objective", "depends_on", "capabilities", "evidence"}
        if not isinstance(node, dict) or not required <= set(node) or set(node) - required - {"when", "window"}:
            raise ValueError("每个任务需明确ID、Agent、目标、依赖、能力和交付证据。")
        if (
            not isinstance(node["id"], str)
            or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,63}", node["id"])
            or node["id"] in ids
        ):
            raise ValueError("任务ID需唯一，允许短字母、数字、下划线和连字符。")
        if "window" in node:
            window = node["window"]
            from period_analysis import _dates

            if not isinstance(window, dict) or set(window) != {"start", "end"}:
                raise ValueError("查询窗口需要start/end。")
            _dates(window["start"], window["end"])
        ids.append(node["id"])
        if node["agent"] not in ROLES:
            raise ValueError("未知业务Agent。")
        if not isinstance(node["objective"], str) or not 1 <= len(node["objective"]) <= 400:
            raise ValueError("任务目标需1至400字。")
        for key in ["depends_on", "capabilities", "evidence"]:
            if not isinstance(node[key], list) or not all(isinstance(x, str) for x in node[key]):
                raise ValueError("依赖、能力与证据需字符串数组。")
        node["evidence"] = [{"review_samples": "comments"}.get(x, x) for x in node["evidence"]]
        if not node["capabilities"] or not node["evidence"] or not set(node["evidence"]) <= EVIDENCE:
            raise ValueError("任务需明确已知能力和证据类型。")
        if not set(node["capabilities"]) <= set(CAPABILITIES):
            raise ValueError("未知能力不能冒充已接入工具。")
        available = {c for c in node["capabilities"] if CAPABILITIES[c]["status"] == "available"}
        if not available <= set(ROLES[node["agent"]]["capabilities"]):
            raise ValueError("任务申请了不属于该业务Agent的能力。")
    for node in nodes:
        if node["id"] in node["depends_on"] or not set(node["depends_on"]) <= set(ids):
            raise ValueError("任务依赖不存在或依赖自身。")
        if "when" in node:
            cond = node["when"]
            if (
                not isinstance(cond, dict)
                or not {"node", "artifact_kind"} <= set(cond)
                or set(cond) - {"node", "artifact_kind", "path", "operator", "value"}
                or cond["node"] not in node["depends_on"]
                or cond["artifact_kind"] not in EVIDENCE
            ):
                raise ValueError("条件需引用依赖任务的真实证据类型。")
            if set(cond) & {"path", "operator", "value"}:
                if not {"path", "operator", "value"} <= set(cond) or cond["operator"] not in [
                    "gt",
                    "gte",
                    "lt",
                    "lte",
                    "eq",
                    "neq",
                ]:
                    raise ValueError("结果条件需字段路径、比较方式与阈值。")
                if (
                    not isinstance(cond["path"], list)
                    or not 1 <= len(cond["path"]) <= 8
                    or not all(type(x) in [str, int] for x in cond["path"])
                    or type(cond["value"]) not in [str, int, float, bool, type(None)]
                ):
                    raise ValueError("结果条件的路径或阈值无效。")
    done = set()
    while len(done) < len(nodes):
        ready = [n["id"] for n in nodes if n["id"] not in done and set(n["depends_on"]) <= done]
        if not ready:
            raise ValueError("调查计划存在循环依赖。")
        done.update(ready)
    periods = arguments.get("periods")
    if periods is not None:
        from period_analysis import _dates

        if not isinstance(periods, dict) or set(periods) != {
            "current_start",
            "current_end",
            "reference_start",
            "reference_end",
        }:
            raise ValueError("两期日期字段不完整。")
        for prefix in ["current", "reference"]:
            _dates(periods[prefix + "_start"], periods[prefix + "_end"])
    return {"nodes": nodes, "periods": periods}


def evidence_kind(data):
    if data.get("kind") in EVIDENCE:
        return data["kind"]
    if data.get("intent") in EVIDENCE:
        return data["intent"]
    if "sql" in data:
        return "sql"
    if "sample_count" in data and "matched_orders" in data:
        return "comments"
    return "unknown"


def evidence_catalog(artifacts):
    return {
        key: {
            "tool": item["tool"],
            "kind": evidence_kind(item["result"]),
            "row_count": len(item["result"].get("rows", [])),
            "sections": list(item["result"]),
            "data_contract": item["result"].get("data_contract"),
            "scope": copy.deepcopy(item.get("execution_scope", item["scope"])),
            "seller_id": item.get("seller_id", ""),
        }
        for key, item in artifacts.items()
    }


def condition_matches(condition, artifacts):
    import operator

    candidates = [a["result"] for a in artifacts.values() if evidence_kind(a["result"]) == condition["artifact_kind"]]
    if not candidates:
        return None
    if "path" not in condition:
        return True
    unknown = False
    for data in candidates:
        try:
            value = data
            for key in condition["path"]:
                value = value[key]
            if value is None:
                unknown = True
                continue
            op = {
                "gt": operator.gt,
                "gte": operator.ge,
                "lt": operator.lt,
                "lte": operator.le,
                "eq": operator.eq,
                "neq": operator.ne,
            }[condition["operator"]]
            if op(value, condition["value"]):
                return True
        except (KeyError, IndexError, TypeError):
            unknown = True
    return None if unknown else False

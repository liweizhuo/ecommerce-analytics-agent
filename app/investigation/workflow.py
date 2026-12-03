"""调查阶段图：计划→专业执行→评估补查→综合；不增加隐式模型审查调用。"""

import copy
import json
import operator
from typing import Annotated

from execution_limits import investigation_followup_rounds
from langgraph.graph import END, START, StateGraph
from langsmith.run_helpers import tracing_context
from typing_extensions import TypedDict

from .contracts import CAPABILITIES, validate_plan
from .handoff import build_handoff


class WorkflowState(TypedDict, total=False):
    pending: dict
    result: dict
    latest: dict
    round: int
    again: bool
    delivery: dict
    steps: Annotated[list, operator.add]
    seen: list
    rejected: list


def prepare_followups(result, latest, seen, round_number):
    """只接受本轮真实交付引用，业务能力仍由既有计划校验器验证。"""
    nodes, rejected, signatures = [], [], list(seen)
    known = set(result["artifacts"])
    for parent in latest["plan"]["nodes"]:
        handoff = latest["nodes"][parent["id"]].get("handoff", {})
        for proposal in handoff.get("suggested_followups", []):
            try:
                if not isinstance(proposal, dict) or set(proposal) != {
                    "agent",
                    "objective",
                    "capabilities",
                    "evidence",
                    "reason",
                    "source_ids",
                }:
                    raise ValueError("补查需职责、目标、能力、结果类型、理由与来源")
                refs = proposal["source_ids"]
                if (
                    not isinstance(refs, list)
                    or not refs
                    or not all(isinstance(ref, str) and ref in known and ref in handoff["source_ids"] for ref in refs)
                ):
                    raise ValueError("补查来源不属于实际交付")
                if not isinstance(proposal["reason"], str) or not proposal["reason"].strip():
                    raise ValueError("补查需说明已有发现与新任务的关系")
                node = {key: proposal[key] for key in ["agent", "objective", "capabilities", "evidence"]}
                if parent.get("window"):
                    node["window"] = copy.deepcopy(parent["window"])
                signature = json.dumps(node, ensure_ascii=False, sort_keys=True)
                if signature in signatures:
                    continue
                node.update(id="followup_" + str(round_number) + "_" + str(len(nodes)), depends_on=[])
                while node["id"] in result["nodes"]:
                    node["id"] += "_next"
                node["objective"] += "；补查理由：" + proposal["reason"]
                candidate = {"nodes": nodes + [node], "periods": result["plan"].get("periods")}
                validate_plan(candidate)
                if not any(CAPABILITIES[cap]["status"] == "available" for cap in node["capabilities"]):
                    raise ValueError("建议只包含未接入能力，保留为缺口而不重复执行")
                nodes.append(node)
                signatures.append(signature)
            except (ValueError, TypeError, KeyError) as exc:
                rejected.append({"parent": parent["id"], "reason": str(exc)})
    return {"nodes": nodes, "periods": result["plan"].get("periods")}, rejected, signatures


async def run_workflow(arguments, *, execute, compose, validate=None, max_followup_rounds=None):
    if max_followup_rounds is None:
        max_followup_rounds = investigation_followup_rounds()
    if type(max_followup_rounds) is not int or max_followup_rounds < 0:
        raise ValueError("补查轮数必须为非负整数")

    def plan(state):
        return {"pending": validate_plan(arguments), "round": 0, "seen": [], "rejected": [], "steps": ["plan"]}

    async def execute_round(state):
        prior = copy.deepcopy(state.get("result", {}).get("artifacts", {}))
        try:
            current = await execute(copy.deepcopy(state["pending"]), prior)
        except Exception as exc:
            if "result" not in state:
                raise
            # A failed supplementary investigation must not discard the first round.
            current = {
                "task_id": "followup_error_" + str(state["round"]),
                "plan": copy.deepcopy(state["pending"]),
                "status": "partial",
                "artifacts": {},
                "events": [],
                "gaps": [{"gap": "补查未完成，保留已有证据", "error_type": type(exc).__name__}],
                "nodes": {
                    node["id"]: {"status": "failed", "artifacts": {}, "message": type(exc).__name__}
                    for node in state["pending"]["nodes"]
                },
            }
        for node in current["plan"]["nodes"]:
            upstream = dict(prior)
            upstream.update(
                {
                    ref: artifact
                    for ref, artifact in current["artifacts"].items()
                    if ref.split("/")[0] in node["depends_on"]
                }
            )
            current["nodes"][node["id"]]["handoff"] = build_handoff(node, current["nodes"][node["id"]], upstream)
        merged = copy.deepcopy(state.get("result", current))
        if "result" in state:
            if set(merged["artifacts"]) & set(current["artifacts"]):
                raise ValueError("补查不能覆盖已有证据编号")
            merged["plan"]["nodes"].extend(current["plan"]["nodes"])
            merged["nodes"].update(current["nodes"])
            merged["artifacts"].update(current["artifacts"])
            merged["gaps"].extend(current["gaps"])
            merged["events"].extend(current.get("events", []))
            if current["status"] != "completed":
                merged["status"] = "partial"
        workflow = merged.setdefault("workflow", {"round_task_ids": []})
        workflow["round_task_ids"].append(current["task_id"])
        return {"result": merged, "latest": current, "steps": ["execute"]}

    def assess(state):
        pending, rejected, seen = prepare_followups(state["result"], state["latest"], state["seen"], state["round"] + 1)
        again = bool(pending["nodes"]) and state["round"] < max_followup_rounds
        result = copy.deepcopy(state["result"])
        result["workflow"].setdefault("assessments", []).append(
            {
                "round": state["round"],
                "decision": "followup" if again else "compose",
                "proposed_tasks": len(pending["nodes"]),
                "reason": "有来源的具体补查建议" if again else "保留现有发现与未解决问题",
            }
        )
        if pending["nodes"] and not again:
            result["workflow"]["deferred_tasks"] = pending["nodes"]
        return {
            "result": result,
            "pending": pending,
            "again": again,
            "round": state["round"] + int(again),
            "rejected": state["rejected"] + rejected,
            "seen": seen,
            "steps": ["assess"],
        }

    async def summarize(state):
        result = copy.deepcopy(state["result"])
        result["workflow"].update(steps=state["steps"] + ["compose"], rejected_followups=state["rejected"])
        delivery = await compose(result)
        return {"result": result, "delivery": delivery, "steps": ["compose"]}

    async def validate_delivery(state):
        result, delivery = copy.deepcopy(state["result"]), copy.deepcopy(state["delivery"])
        known = set(result["artifacts"])
        for node in result["nodes"].values():
            handoff = node.get("handoff", {})
            if not set(handoff.get("source_ids", [])) <= known:
                raise ValueError("专业交付引用了本轮不存在的来源")
        if validate is not None:
            await validate(result, delivery)
        result["workflow"]["steps"] = state["steps"] + ["validate"]
        return {"result": result, "delivery": delivery, "steps": ["validate"]}

    graph = StateGraph(WorkflowState)
    for name, action in [
        ("plan", plan),
        ("execute", execute_round),
        ("assess", assess),
        ("compose", summarize),
        ("validate", validate_delivery),
    ]:
        graph.add_node(name, action)
    graph.add_edge(START, "plan")
    graph.add_edge("plan", "execute")
    graph.add_edge("execute", "assess")
    graph.add_conditional_edges("assess", lambda state: state["again"], {True: "execute", False: "compose"})
    graph.add_edge("compose", "validate")
    graph.add_edge("validate", END)
    with tracing_context(enabled=False):
        state = await graph.compile().ainvoke({}, config={"recursion_limit": 4 * (max_followup_rounds + 1) + 4})
    return state["result"], state["delivery"]

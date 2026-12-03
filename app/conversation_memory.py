"""有来源的对象与有界会话摘要；历史只供理解，不进入本轮证据集合。"""

import copy
import json
import re
from pathlib import Path

from analytics import CATEGORIES


def memory_limits():
    data = json.loads(
        (Path(__file__).resolve().parents[1] / "configs/conversation_memory.json").read_text(encoding="utf-8")
    )
    for key in ["max_recent_turns", "max_summary_chars", "max_entities", "checkpoint_scan_limit"]:
        if type(data.get(key)) is not int or data[key] <= 0:
            raise ValueError("记忆阈值必须为正整数：" + key)
    return data


def entity_type(item):
    return item.get("entity_type", "seller" if item.get("seller_id") else "unknown")


def remember_result(state, data, question, evidence_id="T1", turn_id=None):
    rows = data.get("rows", [])
    if not isinstance(rows, list) or not rows:
        return
    kind, field = data.get("group_by"), "group"
    if data.get("intent") != "ranking":
        dimensions = {
            "product_id": "product",
            "seller_id": "seller",
            "category": "category",
            "customer_state": "state",
            "customer_city": "city",
            "customer_unique_id": "customer",
        }
        present = [
            (key, value)
            for key, value in dimensions.items()
            if all(isinstance(row, dict) and row.get(key) is not None for row in rows)
        ]
        if len(present) != 1:
            return
        field, kind = present[0]
    if not kind and data.get("intent") == "ranking":
        # Old versions only remembered seller rankings. New tool results explicitly
        # carry group_by; product/customer hashes must never be inferred by length.
        if all(re.fullmatch(r"[0-9a-f]{32}", str(row.get("group", ""))) for row in rows):
            kind = "seller"
    if kind not in {"seller", "product", "category", "state", "city", "customer"}:
        return
    objects, seen = [], set()
    for row in rows[: memory_limits()["max_entities"]]:
        value = row.get(field)
        if value is None:
            continue
        value = str(value)
        if not value or value in seen:
            continue
        seen.add(value)
        if kind == "category":
            value = {label: key for key, label in CATEGORIES.items()}.get(value, value)
        item = {
            "ref": "rank:" + str(len(objects) + 1),
            "entity_type": kind,
            "entity_id": value,
            "label": str(row.get(field)),
            "orders": row.get("orders"),
        }
        if kind == "seller":
            item["seller_id"] = value
        objects.append(item)
    if objects:
        state["entity_context"] = {
            "context_only": True,
            "scope": copy.deepcopy(state["scope"]),
            "source_scope": copy.deepcopy(data.get("scope", state["scope"])),
            "source_question": question,
            "source_turn_id": turn_id,
            "evidence_id": evidence_id,
            "objects": objects,
            "focused_ref": objects[0]["ref"] if len(objects) == 1 else None,
        }


def record_turn(state, response):
    for ref, data in response.get("evidence", {}).items():
        if isinstance(data, dict):
            remember_result(state, data, response["question"], ref, response.get("turn_id"))
    memory = copy.deepcopy(state.get("memory", {"version": "conversation-memory-v1", "turns": []}))
    text = re.sub(r"\[T\d+\]", "", response.get("answer", ""))
    workflow = response.get("investigation_workflow", {})
    investigation = {
        "steps": workflow.get("steps", []),
        "deferred_objectives": [node.get("objective") for node in workflow.get("deferred_tasks", [])],
    }
    turn = {
        "turn_id": response.get("turn_id"),
        "question": response["question"],
        "scope": copy.deepcopy(response.get("scope", state["scope"])),
        "summary": text[: memory_limits()["max_summary_chars"]],
        "status": response.get("status"),
        "investigation": investigation,
    }
    memory["turns"] = [item for item in memory["turns"] if item.get("turn_id") != turn["turn_id"]] + [turn]
    memory["turns"] = memory["turns"][-memory_limits()["max_recent_turns"] :]
    state["memory"] = memory


def memory_context(state):
    turns = state.get("memory", {}).get("turns", [])
    return {
        "context_only": True,
        "source_turn_ids": [turn["turn_id"] for turn in turns],
        "turns": copy.deepcopy(turns),
        "focus": copy.deepcopy(state.get("entity_focus", [])),
        "instruction": "历史摘要只用于理解和规划；当前结论需本轮重新取证，不生成历史T引用。",
    }

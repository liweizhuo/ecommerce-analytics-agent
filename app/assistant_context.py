"""
会话初始化与已有对象引用恢复。

这里只处理已知范围、真实排名引用和无歧义的本地快捷查询。一般业务意图交给协调器模型判断，
不在这里扩充自然语言关键词路由。调用者传入的会话会先复制，避免失败请求改坏已保存状态。
"""

import copy
import re

from analytics import CATEGORIES, category_name
from conversation_context import restore_context


def explicit_order_ranking(question):
    q = re.sub(r"[\s？?。！!，,]", "", question)
    match = re.fullmatch(
        r"(?:请问|查一下|帮我查一下|查询|请查)?(?:哪个|哪一个|哪家|哪位)(商家|卖家|品类|州|城市)的?(?:订单数|订单量|订单数量)(?:是)?最多",
        q,
    )
    return (
        {
            "kind": "ranking",
            "group": {"商家": "seller", "卖家": "seller", "品类": "category", "州": "state", "城市": "city"}[
                match.group(1)
            ],
            "metric": "orders",
            "limit": 1,
        }
        if match
        else None
    )


def new_state(scope):
    return {
        "default_scope": dict(scope),
        "scope": dict(scope),
        "seller_id": "",
        "last_observation": None,
        "recent_questions": [],
        "history": [],
    }


def prior_observation(state):
    """历史只供承接语义；保留真实来源范围，未知轮次明确标记，永不生成 T 编号。"""
    data = state.get("last_observation")
    if not data or "error" in data:
        return None
    origin = state.get("last_observation_origin", {})
    for index, turn in reversed(list(enumerate(state.get("history", []), 1))):
        if any(value == data for value in turn.get("evidence", {}).values()):
            origin = {
                "turn_id": turn.get("turn_id", "history:" + str(index)),
                "scope": data.get("scope", turn.get("scope")),
            }
            break
    scope = data.get("scope", origin.get("scope"))
    return {
        "context_only": True,
        "source_turn_id": origin.get("turn_id", "legacy:unknown"),
        "scope": copy.deepcopy(scope),
        "same_scope": scope == state["scope"],
        "data": copy.deepcopy(data),
    }


def record_observation_origin(state, evidence, turn_id):
    """只为本轮实际取证的最后观察登记来源；失败反馈不能冒充新事实。"""
    for eid, data in reversed(list(evidence.items())):
        if state.get("last_observation") == data:
            state["last_observation_origin"] = {
                "turn_id": turn_id,
                "scope": copy.deepcopy(data.get("scope", state["scope"])),
                "evidence_id": eid,
            }
            break


def prepare(question, state):
    state = copy.deepcopy(state)
    state.pop("reference_binding", None)
    q = question.strip()
    from period_analysis import refresh_legacy_period_context

    state["last_observation"] = refresh_legacy_period_context(state.get("last_observation"))
    previous = prior_observation(state)
    state["prior_observation"] = previous
    context = state.get("entity_context", {})
    stale = (context and context.get("scope") != state["scope"]) or (
        previous and previous["scope"] is not None and not previous["same_scope"]
    )
    if stale:
        state["seller_id"] = ""
        state.pop("entity_context", None)
        state.pop("entity_focus", None)
        state["last_observation"] = None
        if any(phrase in q for phrase in ["接着上次", "接上次", "沿用上次", "继续上次"]):
            return state, "上次结果的分析范围与当前范围不同，请在当前范围重新查询后再继续。"
    aliases = {
        **{v: k for k, v in CATEGORIES.items()},
        "母婴": "baby",
        "床品": "bed_bath_table",
        "男装": "fashion_male_clothing",
    }
    matched = {value for label, value in aliases.items() if label in q}
    if len(matched) == 1:
        category = next(iter(matched))
        if category != state["scope"]["category"]:
            state["scope"]["category"] = category
            state["seller_id"] = ""
            state["last_observation"] = None
            state.pop("entity_context", None)
            state.pop("entity_focus", None)
            state["prior_observation"] = None
    if matched and any(word in q for word in ["整个", "全品类", "整体", "总体"]):
        state["seller_id"] = ""
        state["last_observation"] = None
        state["entity_context"] = {
            "scope": copy.deepcopy(state["scope"]),
            "objects": [],
            "focused_ref": None,
            "source_question": q,
        }
    else:
        restore_context(state)
    if any(phrase in q for phrase in ["接着上次", "接上次", "沿用上次", "继续上次"]):
        history = state.get("history", [])
        origin_scope = previous["scope"] if previous else (history[-1].get("scope") if history else None)
        if origin_scope != state["scope"]:
            return state, "无法确认上次结果与当前范围完全一致，请在当前范围重新查询后再继续。"
    ordinal = re.search(r"第([一二三四五六七八九十0-9]+)个?(?:商家|卖家)", q)
    if ordinal:
        index = {"一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}.get(
            ordinal.group(1), int(ordinal.group(1)) if ordinal.group(1).isdigit() else 0
        )
        rows = [
            {"group": x["seller_id"]} for x in state.get("entity_context", {}).get("objects", []) if x.get("seller_id")
        ] or (
            (state.get("last_observation") or {}) if (state.get("prior_observation") or {}).get("same_scope") else {}
        ).get("rows", [])
        if not 1 <= index <= len(rows) or not re.fullmatch(r"[0-9a-f]{32}", str(rows[index - 1].get("group", ""))):
            return state, "请先明确一份商家排名，再指定要查看第几个商家。"
        state["seller_id"] = rows[index - 1]["group"]
        state["reference_binding"] = {
            "rank": index,
            "seller_id": state["seller_id"],
            "requested_kind": "delivery" if any(x in q for x in ["配送", "履约"]) else None,
        }
    if state.get("reference_binding") and state.get("entity_context"):
        for obj in state["entity_context"]["objects"]:
            if obj.get("seller_id") and obj["seller_id"] == state["seller_id"]:
                state["entity_context"]["focused_ref"] = obj["ref"]
    bare = re.sub(r"[？?。！!\s]|品类|类目|用品|分析|看看", "", q)
    if bare in aliases or q in CATEGORIES:
        if q in CATEGORIES:
            state["scope"]["category"] = q
        return state, f"你想了解{category_name(state['scope']['category'])}的销售表现、顾客评价，还是配送情况？"
    return state, None


def build_model_context(question, state, evidence, trace, business, plan):
    """构造一轮决策的真实上下文，不夹带 UI 状态或修改已存证据。

    历史观察独立标记 context_only，不能当成本轮来源或参与引用校验。工具反馈保留失败请求，
    使模型能够修正字段/参数，而不是遇到错误就让用户重新描述问题。
    """
    from assistant_reporting import compact
    from investigation.contracts import capability_catalog

    content = {
        "question": question,
        "scope": state["scope"],
        "focus_seller": state["seller_id"],
        "reference_binding": state.get("reference_binding"),
        "prior_observation": {**state["prior_observation"], "data": compact(state["prior_observation"]["data"])}
        if state.get("prior_observation") and state["prior_observation"]["same_scope"]
        else None,
        "observations": {k: compact(v) for k, v in evidence.items()},
        "agent_reports": [{"agent": t.get("agent"), "report": t.get("result")} for t in trace if t.get("agent")],
        "business": business,
        "recent_questions": state["recent_questions"][-2:],
    }
    if evidence and content["prior_observation"]:
        previous = content["prior_observation"]["data"]
        content["prior_observation"]["data"] = {
            key: previous[key] for key in ("kind", "intent", "scope") if key in previous
        }
    content["tool_feedback"] = [
        {
            "tool": t["tool"],
            "arguments": t.get("arguments"),
            "error": t.get("error"),
            "evidence_id": t.get("evidence_id"),
            "result": {"sql_tables": t.get("result", {}).get("sql_tables")} if t["tool"] == "describe_data" else None,
        }
        for t in trace[-2:]
        if t.get("transport") in ["mcp-stdio", "host-feedback"]
    ]
    tables = business.get("sql_tables", {})
    content["sql_field_index"] = {
        column: [table for table, columns in tables.items() if column in columns]
        for columns in tables.values()
        for column in columns
    }
    content["sql_join_notes"] = (
        "按sql_field_index确认字段所属表；通过order_id关联时注意订单与明细的一对多粒度，先聚合再比较金额。"
    )
    from data_contracts import evidence_context

    content["evidence_context"] = evidence_context(evidence)
    content["investigation_progress"] = {
        "available_sources": list(evidence),
        "successful_queries": [
            {
                "tool": entry["tool"],
                "evidence_id": entry["evidence_id"],
                "columns": list((entry.get("result", {}).get("rows") or [{}])[0]),
            }
            for entry in trace
            if entry.get("evidence_id") and not entry.get("reused_request")
        ],
        "failed_queries": [
            {"tool": entry["tool"], "error": entry["error"]}
            for entry in trace[-3:]
            if entry.get("error") and not entry.get("reused_request")
        ],
        "next_action": "依据现有发现自主选择综合回答、委派或有必要的补查；无需重复已完成查询。",
    }
    content["dashboard_context"] = state.get("dashboard_context")
    from conversation_memory import memory_context

    content["conversation_memory"] = memory_context(state)
    content["entity_context"] = state.get("entity_context")
    content["entity_focus"] = state.get("entity_focus", [])
    content["analysis_plan"] = {k: v for k, v in plan.items() if k not in {"target_objects", "scope"}} if plan else None
    if plan and any(
        obj.get("entity_type") in {"product", "category", "state", "city", "customer"}
        for obj in plan.get("target_objects", [])
    ):
        content["analysis_plan"]["target_objects"] = plan["target_objects"]
    content["domain_capabilities"] = capability_catalog()
    return content


def planning_context(content, business, tools):
    """One planning request contains both target references and real execution options."""
    keys = ["question", "scope", "entity_context", "recent_questions", "conversation_memory", "reference_binding"]
    result = {key: content.get(key) for key in keys}
    result["domain_capabilities"] = content["domain_capabilities"]
    result["business"] = business
    result["direct_tools"] = [
        {"name": tool["function"]["name"], "description": tool["function"].get("description", "")}
        for tool in tools
        if not tool["function"]["name"].startswith("delegate_")
        and tool["function"]["name"] not in {"plan_analysis", "calculate_evidence"}
    ]
    return result

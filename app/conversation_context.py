"""Evidence-backed entity references, independent of the latest tool observation."""

import copy


def remember_ranking(state, data, question, evidence_id="T1"):
    """记住有类型的候选，保留旧调用名供现有工具入口复用。"""
    from conversation_memory import remember_result

    remember_result(state, data, question, evidence_id)


def restore_context(state):
    """从当前范围内的历史依据恢复候选；范围变化后不继承旧对象。"""
    context = state.get("entity_context")
    if context and context.get("scope") != state["scope"]:
        state.pop("entity_context", None)
        return
    if context:
        return
    for turn in reversed(state.get("history", [])):
        if turn.get("scope") != state["scope"]:
            break
        for eid, data in turn.get("evidence", {}).items():
            remember_ranking(state, data, turn["question"], eid)
        if state.get("entity_context"):
            return
    data = state.get("last_observation") or {}
    if data.get("intent") == "ranking" and data.get("scope") == state["scope"]:
        remember_ranking(state, data, "上一轮实际排名", "prior:ranking")


def resolve_reference(state, reference):
    if reference in ["none", "all"]:
        return ""
    for item in state.get("entity_context", {}).get("objects", []):
        if item["ref"] == reference:
            if not item.get("seller_id"):
                raise ValueError("该引用不是商家，请按实际对象类型查询。")
            return item["seller_id"]
    raise ValueError("对象引用不存在，请从本轮提供的真实对象中选择。")


def planning_tool(direct_tools=None):
    from investigation.bridge import delegation_tool

    graph_schema = copy.deepcopy(delegation_tool()["function"]["parameters"])
    return {
        "type": "function",
        "function": {
            "name": "plan_analysis",
            "description": "提交可执行策略和真实对象引用：direct直接查询，investigation提供专业任务图，clarify仅处理真实歧义。表现领先用performance，期间变化用period_change。",
            "parameters": {
                "type": "object",
                "properties": {
                    "kind": {"type": "string", "enum": ["performance", "period_change", "lookup", "review", "clarify"]},
                    "execution": {
                        "type": "string",
                        "enum": ["direct", "investigation", "clarify"],
                        "description": "选择实际执行方式；专业调查同时提供investigation任务图。",
                    },
                    "investigation": graph_schema,
                    "direct_query": {
                        "type": "object",
                        "properties": {
                            "tool": {
                                "type": "string",
                                "enum": list(
                                    direct_tools or ["analyze_data", "readonly_sql", "comments", "compare_periods"]
                                ),
                            },
                            "arguments": {"type": "object", "additionalProperties": True},
                        },
                        "required": ["tool", "arguments"],
                        "additionalProperties": False,
                    },
                    "target_ref": {
                        "type": "string",
                        "description": "entity_context.objects中的ref；分析上轮整组对象用all；查整体或切换对象用none，不猜对象ID。",
                    },
                    "reason": {"type": "string", "description": "任务判断或需要澄清的具体问题。"},
                    "target_refs": {
                        "type": "array",
                        "items": {"type": "string"},
                        "minItems": 1,
                        "description": "分析明确指定的多个候选时，填写真实ref列表；target_ref填none。整组可直接用all。",
                    },
                    "clarification_question": {
                        "type": "string",
                        "description": "仅确实缺少关键上下文时填写，直接面向用户的一句简短问题，不输出内部判断过程。",
                    },
                    "comparison_ref": {
                        "type": "string",
                        "description": "用户明确要求与另一个已知对象比较时，填其真实ref；未指定时省略。",
                    },
                },
                "required": ["kind", "target_ref", "reason", "execution"],
                "additionalProperties": False,
            },
        },
    }


def apply_plan(state, args, available_tools=None):
    """把模型选择的引用解析成真实对象，验证完成后才修改焦点；支持一个、整组和明确子集。"""
    if (
        not {"kind", "target_ref", "reason"} <= set(args)
        or set(args)
        - {
            "kind",
            "target_ref",
            "reason",
            "comparison_ref",
            "clarification_question",
            "target_refs",
            "execution",
            "investigation",
            "direct_query",
        }
        or args["kind"] not in ["performance", "period_change", "lookup", "review", "clarify"]
    ):
        raise ValueError("需要有效任务类型、对象引用和理由。")
    # Validate the execution plan before mutating entity focus. Old stored/test
    # callers may omit execution; newly exposed schemas require an explicit choice.
    args = copy.deepcopy(args)
    mode = args.get("execution", "legacy")
    if mode not in {"legacy", "direct", "investigation", "clarify"} or args.get("execution") == "legacy":
        raise ValueError("未知执行策略。")
    if mode == "investigation":
        from investigation.contracts import validate_plan

        args["investigation"] = validate_plan(args.get("investigation"))
    elif "investigation" in args:
        raise ValueError("专业任务图需要investigation执行策略。")
    if args["kind"] == "clarify" and mode not in {"legacy", "clarify"}:
        raise ValueError("澄清任务不能同时执行调查。")
    if mode == "clarify" and args["kind"] != "clarify":
        raise ValueError("澄清策略需对应澄清任务。")
    if "direct_query" in args:
        query = args["direct_query"]
        if mode != "direct" or not isinstance(query, dict) or set(query) != {"tool", "arguments"}:
            raise ValueError("直接执行需明确工具与参数。")
        if not isinstance(query["tool"], str) or not isinstance(query["arguments"], dict):
            raise ValueError("工具与参数格式无效。")
        if query["tool"].startswith("delegate_") or query["tool"] in {"plan_analysis", "complete_task"}:
            raise ValueError("委派需使用专业调查策略。")
        if available_tools is not None and query["tool"] not in available_tools:
            raise ValueError("计划中的工具未实际开放。")
        if {"scope", "execution_profile"} & set(query["arguments"]):
            raise ValueError("计划不能覆盖宿主范围或执行档位。")
    requested = args.get("target_refs", [])
    if not isinstance(requested, list) or any(not isinstance(ref, str) or ref in {"all", "none"} for ref in requested):
        raise ValueError("对象集合必须由实际候选ref组成")
    from conversation_memory import entity_type

    objects = copy.deepcopy(state.get("entity_context", {}).get("objects", []))

    def select(ref):
        if ref in {"all", "none"}:
            return None
        found = next((item for item in objects if item["ref"] == ref), None)
        if found is None:
            raise ValueError("对象引用不存在，请从本轮提供的真实对象中选择。")
        return found

    target = select(args["target_ref"])
    group = objects if args["target_ref"] == "all" else []
    if requested:
        group = [select(ref) for ref in requested]
        target = None
    seller = target.get("seller_id", "") if target and entity_type(target) == "seller" else ""
    if args["target_ref"] == "all" and not group:
        raise ValueError("当前没有可继承的对象集合。")
    if args["kind"] == "performance" and not target and not group and mode != "investigation":
        raise ValueError("表现调查需要明确单个商家或上轮对象集合。")
    comparison_object = select(args.get("comparison_ref", "none"))
    comparison = (
        comparison_object.get("seller_id", "")
        if comparison_object and entity_type(comparison_object) == "seller"
        else ""
    )
    if comparison and comparison == seller:
        raise ValueError("目标与指定对照为同一商家，请确认对象。")
    if not isinstance(args["reason"], str) or not args["reason"].strip():
        raise ValueError("需要明确任务判断或澄清内容。")
    state["entity_focus"] = copy.deepcopy(group or ([target] if target else []))
    state["seller_id"] = seller
    if state.get("entity_context"):
        state["entity_context"]["focused_ref"] = args["target_ref"] if target else None
    return dict(
        args,
        seller_id=seller,
        comparison_seller_id=comparison,
        target_seller_ids=[x["seller_id"] for x in group if entity_type(x) == "seller"],
        target_objects=group or ([target] if target and entity_type(target) != "seller" else []),
        scope=copy.deepcopy(state["scope"]),
    )

"""Unified question-driven agent. Every data execution crosses real MCP stdio."""

import logging
import time
import uuid

from agent_runtime.chat_bridge import execute as execute_business
from agent_runtime.definitions import AgentDefinition
from agent_runtime.report import render_report
from agent_runtime.runner import run_agent
from analytics import ROOT
from answer_repair import repair_answer, repair_answer_locally
from answer_scope import with_scope
from answer_validation import allowed_numbers as allowed_numbers
from answer_validation import is_qualitative_analysis
from answer_validation import verify_answer as verify_answer
from assistant_cache import cache_key, restore_cached
from assistant_context import build_model_context, explicit_order_ranking, planning_context, record_observation_origin
from assistant_context import new_state as new_state
from assistant_context import prepare as prepare
from assistant_policy import AssistantLimits
from assistant_reporting import (
    blocked_period_answer as blocked_period_answer,
)
from assistant_reporting import (
    compact as compact,
)
from assistant_reporting import (
    grounded_fallback as grounded_fallback,
)
from conversation_checkpoint import invoke_turn
from conversation_context import apply_plan, planning_tool, remember_ranking
from conversation_memory import record_turn
from execution_limits import current_limits, current_profile, promote_for_tool, request_limits
from investigation.bridge import answer_evidence, render_investigation, synthesize
from investigation.contracts import ROLES
from investigation.scheduler import execute_plan
from investigation.workflow import run_workflow
from langsmith.run_helpers import tracing_context
from llm_runtime import (
    BudgetError,
    GuardedClient,
    ModelError,
    UsageStore,
    json_text,
    read_policy,
    read_settings,
)
from mcp_bridge import call, connect, model_tools
from project_paths import DATA_ROOT
from prompts.coordinator import SYSTEM
from prompts.planning import PLAN_SYSTEM
from seller_performance import render_performance
from specialist_agents import execute as execute_specialist
from tool_catalog import coordinator_tools, select_active_tools
from tool_protocol import ToolBatchQueue, parse_tool_request

VERSION = "redis-cache-v39"
LOGGER = logging.getLogger(__name__)


@request_limits
async def run(
    question: str, state: dict, *, settings=None, policy=None, store=None, client=None, task_store=None
) -> tuple[dict, dict]:
    """执行一轮问答，返回结果和新会话状态；保存历史由调用层负责。

    流程：准备范围/对象 → 本地快捷查询或缓存 → 语义规划 → 工具调查 → 证据总结。
    事实表查询始终经过 MCP；所有模型调用共享同一个 job，遵守同一日额和累计授权。
    异常先保留已获得证据，再决定是否能在剩余额度内总结，不把查询失败变成用户歧义。
    """
    question = question.strip()
    policy = policy or read_policy()
    store = store or UsageStore()
    if not 1 <= len(question) <= policy["max_question_chars"]:
        raise ValueError("请输入1—300字的问题。")

    async def initialize(graph_state):
        state = graph_state["conversation"]
        state, clarification = prepare(question, state)
        response = {
            "turn_id": uuid.uuid4().hex,
            "execution_profile": current_profile(),
            "question": question,
            "scope": dict(state["scope"]),
            "seller_id": state["seller_id"],
            "status": "complete",
            "answer": "",
            "trace": [],
            "tokens": 0,
            "unconfirmed_tokens": 0,
            "cache_hit": False,
        }
        direct = explicit_order_ranking(question) if not clarification else None
        if clarification:
            response.update(status="clarify", answer=clarification)
        return {
            "conversation": state,
            "response": response,
            "direct": direct,
            "route": "clarify" if clarification else "direct" if direct else "investigate",
        }

    async def lookup(graph_state):
        state, response, direct = graph_state["conversation"], graph_state["response"], graph_state["direct"]
        async with connect() as session:
            args = dict(direct)
            if direct["group"] == "seller":
                state["seller_id"] = ""
            if state["seller_id"]:
                args["seller_id"] = state["seller_id"]
            data = await call(session, "analyze_data", args, state["scope"])
        response.update(
            evidence={"T1": data},
            trace=[
                {
                    "transport": "mcp-stdio",
                    "tool": "analyze_data",
                    "arguments": args,
                    "scope": dict(state["scope"]),
                    "result": data,
                    "evidence_id": "T1",
                }
            ],
            answer=grounded_fallback({"T1": data}, question),
            answer_source="verified_direct_ranking",
        )
        if data.get("rows"):
            first = data["rows"][0]
            label = {"seller": "商家", "category": "品类", "state": "州", "city": "城市"}[direct["group"]]
            response["answer"] = f"当前范围订单数最多的{label}是 {first['group']}，共 {first['orders']:,} 单。[T1]"
            if direct["group"] == "seller":
                response["answer"] += "（按单商家订单归属统计。）"
        else:
            response["answer"] = "当前范围没有满足排名条件的对象。"
        remember_ranking(state, data, question)
        state["last_observation"] = data
        state["recent_questions"] = (state["recent_questions"] + [question])[-4:]
        record_observation_origin(state, response["evidence"], response["turn_id"])
        record_turn(state, response)
        return {"response": response, "conversation": state}

    async def investigate(graph_state):
        response, updated = await _investigate(
            question,
            graph_state["conversation"],
            graph_state["response"],
            settings=settings,
            policy=policy,
            store=store,
            client=client,
            task_store=task_store,
        )
        return {"response": response, "conversation": updated}

    with tracing_context(enabled=False):
        outcome = await invoke_turn(initialize, lookup, investigate, {"conversation": state, "steps": []})
    response = outcome["response"]
    response["orchestration"] = {"engine": "langgraph", "steps": outcome["steps"]}
    return response, outcome["conversation"]


async def _investigate(question, state, response, *, settings, policy, store, client, task_store=None):
    """兼容现有协调工具循环；调查 DAG 已迁移，逐步拆分此节点而不复制业务逻辑。"""
    settings = settings or read_settings()
    data_version = (DATA_ROOT / "database/olist.duckdb").stat().st_mtime_ns
    key = cache_key(question, state, settings, VERSION, data_version)
    restored = restore_cached(store, key, policy["cache_ttl_seconds"], state, question)
    if restored is not None:
        return restored
    limits = AssistantLimits.from_policy(policy)
    budget = limits.runtime_policy(policy)
    job = store.job(key)
    client = client or GuardedClient(settings, budget, store)
    if isinstance(client, GuardedClient):
        client = GuardedClient(settings, budget, store, client.transport)
    started = time.monotonic()
    evidence = {}
    seen = set()
    analysis_plan = None
    plan_feedback = ""
    planning_required = bool(state.get("entity_context", {}).get("objects")) and not state.get("reference_binding")
    try:
        async with connect() as session:
            local_tools = await model_tools(session)
            tools = coordinator_tools(local_tools)

            context = await call(session, "describe_data", {}, state["scope"])
            if state.get("reference_binding"):
                binding = await call(session, "change_context", {"seller_id": state["seller_id"]}, state["scope"])
                response["trace"].append(
                    {
                        "transport": "mcp-stdio",
                        "tool": "change_context",
                        "arguments": {"seller_id": state["seller_id"]},
                        "scope": dict(state["scope"]),
                        "result": binding,
                        "binding_source": "previous_ranking",
                    }
                )
            response["mcp"] = {
                "transport": "stdio",
                "server": "Olist Data Tools",
                "available_external_server": "Hugging Face public MCP",
                "discovered_tools": [t["function"]["name"] for t in local_tools],
                "coordinator_tools": [t["function"]["name"] for t in tools],
            }
            previous = state.get("last_observation") or {}
            if previous.get("refresh_required"):
                old_check = previous if previous.get("kind") == "period_check" else previous.get("period_check", {})
                periods = {row.get("period"): row for row in old_check.get("rows", [])}
                if {"current", "reference"} <= set(periods):
                    args = {
                        "current_start": periods["current"]["start"],
                        "current_end": periods["current"]["end"],
                        "reference_start": periods["reference"]["start"],
                        "reference_end": periods["reference"]["end"],
                        "period_type": "custom",
                        "seller_id": state["seller_id"],
                    }
                    fresh = await call(session, "compare_periods", args, state["scope"])
                    evidence["T1"] = fresh
                    state["last_observation"] = fresh
                    response["trace"].append(
                        {
                            "transport": "mcp-stdio",
                            "tool": "compare_periods",
                            "arguments": args,
                            "scope": dict(state["scope"]),
                            "result": fresh,
                            "evidence_id": "T1",
                            "reason": "按新策略沿用用户原日期刷新旧结果",
                        }
                    )
            business = {"definitions": context["definitions"], "sql_tables": context["sql_tables"]}
            queue = ToolBatchQueue()
            while queue.has_work(limits.max_decisions):
                if time.monotonic() - started > current_limits().agent_timeout_seconds:
                    raise BudgetError("本次分析达到时间上限，已有结果保留。")
                content = build_model_context(question, state, evidence, response["trace"], business, analysis_plan)
                active_tools = select_active_tools(tools, state["seller_id"])
                system = SYSTEM
                if not state["seller_id"]:
                    active_tools = [t for t in active_tools if t["function"]["name"] != "delegate_seller_performance"]
                if planning_required and analysis_plan is None:
                    content = planning_context(content, business, tools)
                    content["feedback"] = plan_feedback
                    direct_names = [
                        tool["function"]["name"]
                        for tool in tools
                        if not tool["function"]["name"].startswith("delegate_")
                        and tool["function"]["name"] not in {"plan_analysis", "calculate_evidence"}
                    ]
                    active_tools = [planning_tool(direct_names)]
                    system = PLAN_SYSTEM
                decision_client = client
                if evidence and isinstance(client, GuardedClient):
                    decision_client = GuardedClient(
                        settings,
                        dict(
                            client.policy,
                            question_token_budget=max(
                                1, budget["question_token_budget"] - limits.summary_reserve_tokens
                            ),
                        ),
                        store,
                        client.transport,
                    )
                message = await queue.call(
                    decision_client,
                    [{"role": "system", "content": system}, {"role": "user", "content": json_text(content)}],
                    job,
                    "answer",
                    active_tools,
                    auto_tools=True,
                )
                try:
                    parsed_call = parse_tool_request(message, {tool["function"]["name"] for tool in active_tools})
                except ValueError as protocol_error:
                    plan_feedback = str(protocol_error)
                    state["last_observation"] = {"error": plan_feedback}
                    response["trace"].append(
                        {"tool": "tool_protocol", "transport": "host-feedback", "error": plan_feedback}
                    )
                    continue
                calls = message.get("tool_calls") or []
                if not calls and planning_required and analysis_plan is None:
                    plan_feedback = "请先提交结构化分析计划，尚不能用旧排名回答原因。"
                    continue
                if not calls:
                    answer = str(message.get("content") or "").strip()
                    response["draft_answer"] = answer
                    if not answer:
                        raise ValueError("模型未给出回答。")
                    if evidence:
                        repaired = await repair_answer(answer, evidence, question, client, job)
                        answer = repaired.answer
                        response["answer_quality"] = repaired.metadata()
                        response["answer_method"] = repaired.metadata()["mode"]
                        if repaired.issues:
                            response["answer_validation"] = "；".join(
                                dict.fromkeys(item["error"] for item in repaired.issues)
                            )
                            response["answer_repaired_locally"] = True
                    if not evidence:
                        if is_qualitative_analysis(answer):
                            response["answer_method"] = "qualitative_analysis_without_query"
                        else:
                            answer = grounded_fallback({}, question)
                            response["answer_repaired_locally"] = True
                            response["status"] = "partial"
                    response["answer"] = blocked_period_answer(evidence) or answer
                    break
                name, args = parsed_call
                if name == "plan_analysis" or planning_required and analysis_plan is None:
                    if name != "plan_analysis":
                        plan_feedback = "请先调用plan_analysis确定对象和任务。"
                        continue
                    try:
                        if isinstance(client, GuardedClient) and "execution" not in args:
                            raise ValueError("计划需要execution执行策略：direct、investigation或clarify。")
                        analysis_plan = apply_plan(state, args, {tool["function"]["name"] for tool in tools})
                    except ValueError as exc:
                        plan_feedback = str(exc)
                        continue
                    response["analysis_plan"] = analysis_plan
                    response["trace"].append(
                        {
                            "tool": "plan_analysis",
                            "transport": "host-planning",
                            "arguments": args,
                            "scope": dict(state["scope"]),
                            "result": analysis_plan,
                        }
                    )
                    if analysis_plan["kind"] == "clarify":
                        clarification = args.get("clarification_question") or (
                            args["reason"]
                            if len(args["reason"]) <= 120
                            and args["reason"].startswith(("你", "请"))
                            and args["reason"].endswith(("？", "?"))
                            else "你希望重点了解哪些对象或指标？"
                        )
                        response.update(status="clarify", answer=clarification)
                        break
                    if state["seller_id"]:
                        state["reference_binding"] = {
                            "seller_id": state["seller_id"],
                            "source": "structured_plan",
                            "requested_kind": None,
                        }
                    if analysis_plan.get("execution") == "investigation":
                        name, args = "delegate_investigation", analysis_plan["investigation"]
                    elif analysis_plan.get("execution") == "direct" and analysis_plan.get("direct_query"):
                        name = analysis_plan["direct_query"]["tool"]
                        args = analysis_plan["direct_query"]["arguments"]
                    elif (
                        analysis_plan["kind"] == "performance"
                        and state["seller_id"]
                        and "execution" not in analysis_plan
                    ):
                        name = "delegate_seller_performance"
                        args = {}
                    else:
                        continue
                if promote_for_tool(name):
                    limits = AssistantLimits.from_policy(policy)
                    budget = limits.runtime_policy(policy)
                    if isinstance(client, GuardedClient):
                        client = GuardedClient(settings, budget, store, client.transport)
                    response["execution_profile"] = current_profile()
                if name not in response["mcp"]["coordinator_tools"]:
                    raise ValueError("未知工具。")
                if (
                    name
                    in [
                        "analyze_data",
                        "readonly_sql",
                        "comments",
                        "check_periods",
                        "compare_periods",
                        "change_contributions",
                    ]
                    and "seller_id" not in args
                    and state["seller_id"]
                ):
                    args["seller_id"] = state["seller_id"]
                binding = state.get("reference_binding")
                if binding and name in [
                    "analyze_data",
                    "readonly_sql",
                    "comments",
                    "check_periods",
                    "compare_periods",
                    "change_contributions",
                ]:
                    args["seller_id"] = binding["seller_id"]
                if (
                    binding
                    and name == "change_context"
                    and args.get("seller_id", binding["seller_id"]) != binding["seller_id"]
                ):
                    raise ValueError("本轮商家已由上一轮排名绑定，不能重新排序换对象。")
                if (
                    binding
                    and binding.get("requested_kind") == "delivery"
                    and name == "analyze_data"
                    and args.get("kind", "summary") != "delivery"
                ):
                    state["last_observation"] = {
                        "error": "用户只要求已绑定商家的配送，请调用analyze_data(kind=delivery)，不要重新排名。"
                    }
                    continue
                if name == "change_context" and "seller_id" not in args and not args.get("category"):
                    args["seller_id"] = state["seller_id"]
                identity = json_text({"name": name, "args": args, "scope": state["scope"]})
                if identity in seen:
                    from execution_feedback import repeat_feedback

                    reused = repeat_feedback(response["trace"], name, args, state["scope"])
                    feedback = json_text(reused)
                    response["trace"].append(
                        {
                            "transport": "host-feedback",
                            "tool": name,
                            "arguments": args,
                            "scope": dict(state["scope"]),
                            "error": feedback,
                            "reused_request": True,
                            "evidence_id": reused.get("evidence_id"),
                            "reuse_status": reused["status"],
                        }
                    )
                    state["last_observation"] = {"error": feedback}
                    continue
                seen.add(identity)
                t = time.monotonic()
                entry = {"transport": "mcp-stdio", "tool": name, "arguments": args, "scope": dict(state["scope"])}
                try:
                    if name == "calculate_evidence":
                        from data_contracts import calculate_relation

                        data = calculate_relation(evidence, **args)
                        entry["transport"] = "host-calculation"
                    elif name == "delegate_investigation":
                        investigation_client = client
                        if isinstance(client, GuardedClient):
                            investigation_client = GuardedClient(
                                settings,
                                dict(budget, max_calls_per_question=limits.max_calls),
                                store,
                                client.transport,
                            )
                        investigation_business = dict(
                            business,
                            selected_sellers=[
                                obj for obj in (analysis_plan or {}).get("target_objects", []) if obj.get("seller_id")
                            ],
                            selected_entities=(analysis_plan or {}).get("target_objects", []),
                        )

                        async def execute_round(pending, prior):
                            return await execute_plan(
                                pending,
                                question=question,
                                scope=state["scope"],
                                seller_id=state["seller_id"],
                                session=session,
                                local_tools=local_tools,
                                client=investigation_client,
                                job=job,
                                business=investigation_business,
                                store=task_store,
                                **({"prior_artifacts": prior} if prior else {}),
                            )

                        async def compose_investigation(outcome):
                            source_map = {}
                            substeps = []
                            node_agents = {n["id"]: ROLES[n["agent"]]["name"] for n in outcome["plan"]["nodes"]}
                            for ref, artifact in outcome["artifacts"].items():
                                eid = "T" + str(len(evidence) + 1)
                                evidence[eid] = artifact["result"]
                                source_map[ref] = eid
                                state["last_observation"] = artifact["result"]
                                if (
                                    artifact["tool"] == "analyze_data"
                                    and artifact.get("arguments", {}).get("group") == "seller"
                                ):
                                    remember_ranking(state, artifact["result"], question, eid)
                                substeps.append(
                                    {
                                        "tool": artifact["tool"],
                                        "transport": "mcp-stdio",
                                        "agent": node_agents[ref.split("/")[0]],
                                        "evidence_id": eid,
                                    }
                                )
                            entry.update(
                                agent="多 Agent 业务调查",
                                transport="agent-delegation",
                                task_id=outcome["task_id"],
                                task_status=outcome["status"],
                                substeps=substeps,
                                nodes={
                                    key: {"agent": value.get("agent"), "status": value["status"]}
                                    for key, value in outcome["nodes"].items()
                                },
                            )
                            data = {
                                "status": outcome["status"],
                                "source_ids": list(source_map.values()),
                                "gaps": outcome["gaps"],
                            }
                            response["answer"] = render_investigation(outcome, source_map)
                            response["answer_source"] = "business_investigation"
                            response["answer_method"] = "verified_facts_fallback"
                            try:
                                if not evidence:
                                    raise ValueError("当前只有数据缺口，无需调用综合模型。")
                                (
                                    response["answer"],
                                    response["sample_findings_by_source"],
                                    response["composition_plan"],
                                ) = await synthesize(
                                    outcome, source_map, evidence, question, state["scope"], investigation_client, job
                                )
                                response["answer_method"] = "coordinator_synthesis"
                                response["answer_contract"] = "grounded_narrative_v2"
                            except (BudgetError, ModelError, ValueError) as exc:
                                response["synthesis_note"] = str(exc)
                            if outcome["status"] != "completed":
                                response["status"] = "partial"
                                entry["partial"] = True
                            return data

                        async def validate_investigation(outcome, delivery):
                            if evidence:
                                sources = answer_evidence(
                                    {
                                        "evidence": evidence,
                                        "sample_findings_by_source": response.get("sample_findings_by_source", {}),
                                    }
                                )
                                repaired = repair_answer_locally(response["answer"], sources, question)
                                response["answer"] = repaired.answer
                                if repaired.issues:
                                    response["answer_quality"] = repaired.metadata()

                        outcome, data = await run_workflow(
                            args, execute=execute_round, compose=compose_investigation, validate=validate_investigation
                        )
                        response["investigation_workflow"] = outcome["workflow"]
                        entry["workflow"] = outcome["workflow"]
                    elif name == "delegate_seller_performance":
                        if not state["seller_id"]:
                            raise ValueError("请先从已查询的对象中确定商家。")
                        task = {
                            "task_type": "performance",
                            "question": question,
                            "scope": dict(state["scope"]),
                            "seller_id": state["seller_id"],
                            "metric": "orders",
                            "comparison_seller_id": (analysis_plan or {}).get("comparison_seller_id", ""),
                        }
                        outcome = await run_agent(
                            AgentDefinition.load(ROOT / "configs/agents/business-performance.md"),
                            task,
                            client=client,
                            usage=store,
                            job=job,
                            **({"store": task_store} if task_store is not None else {}),
                        )
                        entry.update(
                            agent="商品与商家 Agent · 商家表现",
                            transport="agent-delegation",
                            task_id=outcome["task_id"],
                            task_status=outcome["status"],
                            completion=outcome["completion"],
                            substeps=[],
                        )
                        source_ids = []
                        for artifact in outcome["artifacts"].values():
                            eid = "T" + str(len(evidence) + 1)
                            evidence[eid] = artifact["result"]
                            source_ids.append(eid)
                            state["last_observation"] = artifact["result"]
                            entry["substeps"].append(
                                {
                                    "tool": artifact["tool"],
                                    "arguments": artifact["arguments"],
                                    "transport": "mcp-stdio",
                                    "evidence_id": eid,
                                }
                            )
                        data = {"agent": entry["agent"], "status": outcome["status"], "source_ids": source_ids}
                        if outcome["status"] != "completed":
                            entry.update(partial=True, message=outcome.get("message", "调查尚未完成"))
                            response["status"] = "partial"
                    elif name == "delegate_business_agent":
                        outcome = await execute_business(
                            args,
                            question=question,
                            scope=state["scope"],
                            seller_id=state["seller_id"],
                            client=client,
                            usage=store,
                            job=job,
                            **({"task_store": task_store} if task_store is not None else {}),
                        )
                        entry.update(
                            agent="经营与统计 Agent · 两期拆解",
                            transport="agent-delegation",
                            task_id=outcome["task_id"],
                            task_status=outcome["status"],
                            completion=outcome["completion"],
                            substeps=[],
                        )
                        source_ids = []
                        for artifact in outcome["artifacts"].values():
                            eid = "T" + str(len(evidence) + 1)
                            evidence[eid] = artifact["result"]
                            source_ids.append(eid)
                            state["last_observation"] = artifact["result"]
                            entry["substeps"].append(
                                {
                                    "tool": artifact["tool"],
                                    "arguments": artifact["arguments"],
                                    "transport": "mcp-stdio",
                                    "evidence_id": eid,
                                }
                            )
                        data = {
                            "agent": "经营与统计 Agent · 两期拆解",
                            "status": outcome["status"],
                            "source_ids": source_ids,
                            "summary": "已取得可核对数据，可基于现有结果分析；未查询维度见交付记录。"
                            if outcome["status"] == "completed"
                            else outcome.get("message", "任务尚未完成"),
                        }
                        if outcome["status"] != "completed":
                            entry.update(partial=True, message=data["summary"])
                            response["status"] = "partial"
                    elif name.startswith("delegate_"):
                        task = args.get("task", "")
                        if (
                            state.get("reference_binding")
                            and state["reference_binding"].get("requested_kind") == "delivery"
                        ):
                            task += "；仅分析已绑定商家的配送，不重新排名。"
                        outcome = await execute_specialist(
                            name,
                            task,
                            session=session,
                            local_tools=local_tools,
                            scope=state["scope"],
                            seller_id=state["seller_id"],
                            client=client,
                            job=job,
                            business=business,
                            **({"task_store": task_store} if task_store is not None else {}),
                        )
                        entry.update(agent=outcome["agent"], substeps=outcome["steps"], transport="agent-delegation")
                        if outcome.get("partial"):
                            entry.update(partial=True, message=outcome.get("message", ""))
                            response["status"] = "partial"
                        # Each actual worker observation gets its own source ID, so it remains auditable.
                        source_ids = []
                        for observation in outcome["observations"]:
                            eid = "T" + str(len(evidence) + 1)
                            evidence[eid] = observation
                            source_ids.append(eid)
                            if name != "delegate_hub_agent":
                                state["last_observation"] = observation
                        data = {
                            "agent": outcome["agent"],
                            "summary": outcome["summary"],
                            "source_ids": source_ids,
                        }
                    else:
                        data = await call(session, name, args, state["scope"])
                    entry["result"] = data
                    if name == "change_context":
                        state["scope"] = data["scope"]
                        state["seller_id"] = data["seller_id"]
                    elif name != "describe_data" and not name.startswith("delegate_"):
                        eid = "T" + str(len(evidence) + 1)
                        evidence[eid] = data
                        entry["evidence_id"] = eid
                        state["last_observation"] = data
                        if name == "analyze_data" and args.get("group") == "seller":
                            remember_ranking(state, data, question, eid)
                except ValueError as exc:
                    entry["error"] = str(exc)
                    state["last_observation"] = {"error": str(exc)}
                entry["elapsed_seconds"] = round(time.monotonic() - t, 3)
                response["trace"].append(entry)
                if name == "delegate_investigation" and "error" not in entry:
                    break
                if name == "delegate_seller_performance" and "error" not in entry:
                    response["answer"] = render_performance(evidence, outcome["status"])
                    response["answer_source"] = "coordinator_seller_analysis"
                    if not evidence:
                        break
                    continue
                if name == "delegate_business_agent" and "error" not in entry:
                    response["answer"] = render_report(evidence, status=outcome["status"])
                    response["answer_source"] = "coordinator_business_analysis"
                    if entry.get("partial"):
                        response["answer"] += "\n\n调查尚未完成：" + entry.get("message", "已保留取得的证据。")
                    if not evidence:
                        break
                    continue
            else:
                response["status"] = "limited"
                response["answer"] = "本轮已达到分析步数上限，已保留查询结果。"
                if evidence:
                    (
                        response["answer"],
                        response["sample_findings_by_source"],
                        response["composition_plan"],
                    ) = await synthesize(
                        {"plan": {"nodes": []}, "nodes": {}, "gaps": []},
                        {},
                        evidence,
                        question,
                        state["scope"],
                        client,
                        job,
                    )
                    response["answer_method"] = "bounded_evidence_synthesis"
    except Exception as exc:
        while getattr(exc, "exceptions", None) and len(exc.exceptions) == 1:
            exc = exc.exceptions[0]
        if isinstance(exc, (BudgetError, ModelError)):
            LOGGER.info("Analysis stopped: %s", exc)
        else:
            LOGGER.exception("Unexpected assistant failure")
        while getattr(exc, "exceptions", None) and len(exc.exceptions) == 1:
            exc = exc.exceptions[0]
        if isinstance(exc, BudgetError) and not evidence and (analysis_plan or {}).get("target_seller_ids"):
            try:
                async with connect() as fallback_session:
                    data = await call(
                        fallback_session,
                        "seller_group_profile",
                        {"seller_ids": analysis_plan["target_seller_ids"]},
                        state["scope"],
                    )
                evidence["T1"] = data
                state["last_observation"] = data
                response["trace"].append(
                    {
                        "transport": "mcp-stdio",
                        "tool": "seller_group_profile",
                        "arguments": {"seller_ids": analysis_plan["target_seller_ids"]},
                        "scope": dict(state["scope"]),
                        "evidence_id": "T1",
                        "result": data,
                        "reason": "已确认整组对象，使用本地工具保留可核对事实，不调用模型。",
                    }
                )
            except ValueError as local_error:
                response["local_evidence_note"] = str(local_error)
        response["error_type"] = type(exc).__name__
        response.update(
            status="stopped",
            answer=str(exc)
            if isinstance(exc, (BudgetError, ModelError, ValueError))
            else "分析响应格式异常，已有结果已保留。",
        )
        if evidence:
            response.update(
                status="partial", answer=grounded_fallback(evidence, question) + "\n\n" + response["answer"]
            )
            if any(d.get("kind") == "seller_group_profile" for d in evidence.values()):
                response["answer"] = grounded_fallback(evidence, question)
                response["answer_method"] = "verified_group_facts"
        # The exact summary payload is reserved atomically by GuardedClient. A large
        # failed investigation reservation must not veto a smaller valid summary.
        if evidence and isinstance(exc, BudgetError):
            try:
                (
                    response["answer"],
                    response["sample_findings_by_source"],
                    response["composition_plan"],
                ) = await synthesize(
                    {"plan": {"nodes": []}, "nodes": {}, "gaps": []},
                    {},
                    evidence,
                    question,
                    state["scope"],
                    client,
                    job,
                )
                response["answer_method"] = "budgeted_evidence_synthesis"
            except (BudgetError, ModelError, ValueError) as summary_error:
                response["synthesis_note"] = str(summary_error)
                if getattr(summary_error, "draft_answer", None):
                    response["synthesis_rejected_draft"] = summary_error.draft_answer
    response.update(
        scope=dict(state["scope"]),
        seller_id=state["seller_id"],
        evidence=evidence,
        elapsed_seconds=round(time.monotonic() - started, 2),
    )
    usage = store.job_usage(job)
    response.update(tokens=usage["confirmed_tokens"], unconfirmed_tokens=usage["unconfirmed_reserved_tokens"])
    if usage["unconfirmed_reserved_tokens"]:
        response["error_type"] = "ModelError"
        response["model_usage_unconfirmed"] = True
        response["status"] = "partial" if evidence else "stopped"
    if (
        not evidence
        and response["status"] != "clarify"
        and not response.get("answer_repaired_locally")
        and response.get("answer_method") != "qualitative_analysis_without_query"
    ):
        response["answer"] = grounded_fallback({}, question) + (
            "\n\n" + response["answer"] if response.get("error_type") else ""
        )
        gaps = [
            gap["gap"]
            for entry in response["trace"]
            for gap in entry.get("result", {}).get("gaps", [])
            if gap.get("gap")
        ]
        if gaps:
            response["answer"] += "\n\n数据缺口：" + "；".join(dict.fromkeys(gaps))
        response["answer_repaired_locally"] = True
    response["answer"] = with_scope(response["answer"], evidence)
    state["recent_questions"] = (state["recent_questions"] + [question])[-4:]
    record_observation_origin(state, evidence, response["turn_id"])
    record_turn(state, response)
    if response["status"] == "complete":
        state["answer_cache_request"] = {
            "question": question,
            "request_key": key,
            "returned_fingerprint": cache_key(question, state, settings, VERSION, data_version, use_snapshot=False),
        }
        store.cache_put(key, {"response": response, "state": state})
    return response, state

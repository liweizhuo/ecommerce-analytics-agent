import asyncio
import copy
import json
import time
import uuid

from agent_runtime.definitions import AgentDefinition
from assistant_policy import AssistantLimits
from assistant_reporting import compact
from data_contracts import evidence_context
from execution_limits import current_limits, investigation_limits
from llm_runtime import ROOT, BudgetError, GuardedClient, ModelError
from tool_protocol import ToolBatchQueue

from .contracts import CAPABILITIES, ROLES, evidence_catalog, evidence_kind
from .handoff import FOLLOWUP_SCHEMA, specialist_handoff

FINISH = {
    "type": "function",
    "function": {
        "name": "complete_task",
        "description": "提交实际证据、发现和未解决问题；可按实际调查调整原定取证方法。",
        "parameters": {
            "type": "object",
            "properties": {
                "artifact_ids": {"type": "array", "items": {"type": "string"}},
                "summary": {"type": "string"},
                "open_questions": {"type": "array", "items": {"type": "string"}},
                "hypotheses": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "待验证的解释，明确使用可能、推测等措辞，不当作已证实原因。",
                },
                "suggested_followups": FOLLOWUP_SCHEMA,
            },
            "required": ["artifact_ids", "summary", "open_questions"],
            "additionalProperties": False,
        },
    },
}
READ = {
    "type": "function",
    "function": {
        "name": "read_evidence",
        "description": "读取依赖任务的完整证据或指定字段；表格可分页，原始证据始终保存。",
        "parameters": {
            "type": "object",
            "properties": {
                "reference": {"type": "string"},
                "section": {"type": "string"},
                "offset": {"type": "integer", "minimum": 0},
                "limit": {"type": "integer", "minimum": 1, "maximum": 25},
            },
            "required": ["reference"],
            "additionalProperties": False,
        },
    },
}


def read_evidence(upstream, args):
    if set(args) - {"reference", "section", "offset", "limit"} or args.get("reference") not in upstream:
        raise ValueError("只能读取明确依赖任务的真实证据。")
    result = copy.deepcopy(upstream[args["reference"]]["result"])
    section = args.get("section")
    if section:
        if section not in result:
            raise ValueError("证据中没有该字段。")
        result = result[section]
    offset = args.get("offset", 0)
    limit = args.get("limit", 10)
    if type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= 25:
        raise ValueError("分页参数无效。")
    if isinstance(result, list):
        return {
            "reference": args["reference"],
            "section": section,
            "total_rows": len(result),
            "offset": offset,
            "rows": result[offset : offset + limit],
            "has_more": offset + limit < len(result),
        }
    return {"reference": args["reference"], "section": section, "result": result}


def check_completion(task, artifacts, args, upstream=None):
    """检查对象、来源、实际范围及对账；依赖可来自另一期间，但不能改写其原始范围。"""
    if (
        not {"artifact_ids", "summary", "open_questions"} <= set(args)
        or set(args)
        - {"artifact_ids", "summary", "open_questions", "sample_findings", "hypotheses", "suggested_followups"}
        or not isinstance(args["artifact_ids"], list)
    ):
        raise ValueError("完成需实际引用、发现和未解决问题。")
    refs = args["artifact_ids"]
    available = dict(upstream or {})
    available.update(artifacts)
    normalized = []
    for ref in refs:
        if not isinstance(ref, str):
            raise ValueError("证据引用需为字符串。")
        if ref in available:
            canonical = ref
        else:
            parents = [
                key
                for key, a in available.items()
                if any(isinstance(row, dict) and row.get("ref") == ref for row in a["result"].get("rows", []))
            ]
            if len(parents) != 1:
                raise ValueError(
                    "证据引用不存在或不唯一，可选查询结果编号："
                    + ",".join(available)
                    + "；E1等为评论行编号，需对应实际结果。"
                )
            canonical = parents[0]
        if canonical not in normalized:
            normalized.append(canonical)
    refs = normalized
    if not refs:
        raise ValueError("没有可引用的实际证据。")
    if (
        not isinstance(args["summary"], str)
        or not args["summary"].strip()
        or not isinstance(args["open_questions"], list)
        or not all(isinstance(x, str) for x in args["open_questions"])
    ):
        raise ValueError("发现和缺口格式无效。")
    covered = set()
    for ref in refs:
        a = available[ref]
        data = a["result"]
        same_filters = {k: v for k, v in a["scope"].items() if k not in {"start", "end"}} == {
            k: v for k, v in task["scope"].items() if k not in {"start", "end"}
        }
        # Own results belong to this task. Read dependencies may use another period, never another entity/filter.
        if (
            (ref in artifacts and a["scope"] != task["scope"])
            or not same_filters
            or a.get("seller_id", "") != task.get("seller_id", "")
        ):
            raise ValueError("交付对象或范围与任务不符。")
        if data.get("available") is False or data.get("kind") == "empty":
            continue
        if "scope" in data and data["scope"] != a.get("execution_scope", a["scope"]):
            raise ValueError("结果范围与宿主任务不同。")
        if data.get("seller_id", task.get("seller_id", "")) != task.get("seller_id", ""):
            raise ValueError("结果对象与任务不同。")
        if evidence_kind(data) == "change_contributions" and not data.get("reconciliation", {}).get("passed"):
            raise ValueError("贡献尚未对账。")
        if evidence_kind(data) == "sql" and not data.get("rows"):
            continue
        covered.add(evidence_kind(data))
    missing = set(task["node"]["evidence"]) - covered
    # Planned result types are guidance; another valid tool may answer the same business question.
    from answer_validation import verify_answer

    findings = args.get("sample_findings", [])
    if not isinstance(findings, list) or len(findings) > 4:
        raise ValueError("样本诉求最多4项。")

    # Structured quotations are optional; when supplied, they must be genuine.
    for finding in findings:
        if not isinstance(finding, dict) or set(finding) != {
            "artifact_id",
            "comment_ref",
            "quote",
            "translation",
            "issue",
        }:
            raise ValueError("样本项需结果编号、评论编号、原文、译意和具体诉求。")
        ref = finding["artifact_id"]
        if ref not in refs or evidence_kind(available[ref]["result"]) != "comments":
            raise ValueError("样本来源不是已引用的评论结果。")
        row = next(
            (x for x in available[ref]["result"].get("rows", []) if x.get("ref") == finding["comment_ref"]), None
        )
        if (
            not row
            or not isinstance(finding["quote"], str)
            or not finding["quote"].strip()
            or finding["quote"] not in (row.get("full_text") or row.get("text", ""))
        ):
            raise ValueError("原文引文必须逐字存在于指定评论。")
        if (
            not isinstance(finding["translation"], str)
            or not finding["translation"].strip()
            or not isinstance(finding["issue"], str)
            or not finding["issue"].strip()
        ):
            raise ValueError("需具体诉求与译意。")
        verify_answer(finding["translation"], {"quote": {"original_quote": finding["quote"]}}, "")
    warnings = []
    try:
        verify_answer(
            args["summary"],
            {key: available[key]["result"] for key in refs},
            json.dumps(
                {
                    "question": task["question"],
                    "scope": task["scope"],
                    "periods": task.get("periods"),
                    "objective": task["node"].get("objective", ""),
                },
                ensure_ascii=False,
            ),
        )
    except ValueError as exc:
        if "没有结果来源的数字" not in str(exc):
            raise
        warnings.append(str(exc))

    hypotheses = args.get("hypotheses", [])
    followups = args.get("suggested_followups", [])
    if (
        not isinstance(hypotheses, list)
        or not all(isinstance(item, str) for item in hypotheses)
        or not isinstance(followups, list)
    ):
        raise ValueError("假设需为文本列表，补查建议需为任务列表。")
    return {
        "validated_dependency_ids": [ref for ref in refs if ref not in artifacts],
        "hypotheses": hypotheses,
        "suggested_followups": followups,
        "artifact_ids": refs,
        "summary": args["summary"],
        "open_questions": args["open_questions"],
        "covered_evidence": sorted(covered),
        "sample_findings": findings,
        "uncovered_planned_evidence": sorted(missing),
        "summary_validation_warnings": warnings,
    }


@investigation_limits
@specialist_handoff
async def run_worker(task, *, session, local_tools, client, job, store, upstream):
    """在本角色权限内自主查证。证据清单是调查建议，不强制固定答案；缺失能力与已取事实分开保存。"""
    limits = current_limits()
    started = time.monotonic()
    if isinstance(client, GuardedClient):
        client = GuardedClient(
            client.settings,
            AssistantLimits.from_policy(client.policy).runtime_policy(client.policy),
            client.store,
            client.transport,
        )
    node = task["node"]
    definition = AgentDefinition.load(ROOT / "configs/agents" / ("domain-" + node["agent"] + ".md"))
    result = {
        "task_id": uuid.uuid4().hex,
        "parent_id": task["parent_id"],
        "agent": node["agent"],
        "status": "running",
        "task": task,
        "artifacts": {},
        "events": [],
        "completion": None,
    }
    store.save(result)
    missing = [c for c in node["capabilities"] if CAPABILITIES[c]["status"] != "available"]
    if missing:
        result["gaps"] = [{"capability": c, **CAPABILITIES[c]} for c in missing]
        # One unavailable method must not erase the independent, already available investigation.
        if not any(CAPABILITIES[c]["status"] == "available" for c in node["capabilities"]):
            result["status"] = "needs_data"
            store.save(result)
            return result
    requested = set(definition.tools)
    tools = [t for t in local_tools if t["function"]["name"] in set(definition.tools) & requested]
    names = {t["function"]["name"] for t in tools}
    if requested - names:
        result.setdefault("gaps", []).append(
            {"capability": "tool_discovery", "gap": "实际MCP未发现工具：" + ",".join(sorted(requested - names))}
        )
    if not names:
        result["status"] = "needs_data"
        store.save(result)
        return result
    feedback = ""
    seen = set()
    views = []
    try:
        queue = ToolBatchQueue()
        while queue.has_work(limits.worker_steps):
            step = queue.step if queue.pending else queue.decisions
            if time.monotonic() - started > limits.agent_timeout_seconds:
                raise BudgetError("调查达到时间保护，保留已取得证据。")
            context = {
                "task": node["objective"],
                "question": task["question"],
                "objective": node["objective"],
                "targets": task.get("targets", []),
                "dependency_handoffs": task.get("dependency_handoffs", {}),
                "suggested_evidence": node["evidence"],
                "unavailable_capabilities": result.get("gaps", []),
                "scope": task["scope"],
                "seller_id": task.get("seller_id", ""),
                "periods": task.get("periods"),
                "observations": {k: compact(a["result"]) for k, a in result["artifacts"].items()},
                "business": {
                    key: value
                    for key, value in (task.get("business") or {}).items()
                    if key not in {"selected_entities", "selected_sellers"}
                }
                if "readonly_sql" in names
                else None,
                "evidence_context": evidence_context(
                    {
                        **{
                            view["reference"]: upstream[view["reference"]]["result"]
                            for view in views
                            if view["reference"] in upstream
                        },
                        **{ref: artifact["result"] for ref, artifact in result["artifacts"].items()},
                    }
                ),
                "dependency_evidence": evidence_catalog(upstream),
                "evidence_views": [
                    dict(view, result=compact(view["result"])) if isinstance(view.get("result"), dict) else view
                    for view in views
                ],
                "feedback": feedback,
            }
            actual = {
                evidence_kind(a["result"])
                for a in list(result["artifacts"].values())
                + [upstream[view["reference"]] for view in views if view["reference"] in upstream]
                if a["result"].get("available") is not False and a["result"].get("kind") != "empty"
            }
            ready = set(node["evidence"]) <= actual and bool(actual)
            read_nodes = {view["reference"].split("/")[0] for view in views}
            unread = set(node["depends_on"]) - read_nodes
            finish = copy.deepcopy(FINISH)
            known_refs = list(result["artifacts"]) + [view["reference"] for view in views]
            if known_refs:
                finish["function"]["parameters"]["properties"]["artifact_ids"]["items"]["enum"] = known_refs
            finish["function"]["parameters"]["properties"]["artifact_ids"]["description"] = (
                "查询结果编号，如A1；不要把评论行内的E1当成查询编号。"
            )
            if "review_samples" in node["capabilities"]:
                finish["function"]["parameters"]["properties"]["sample_findings"] = {
                    "type": "array",
                    "maxItems": 4,
                    "items": {
                        "type": "object",
                        "properties": {
                            "artifact_id": {"type": "string"},
                            "comment_ref": {"type": "string"},
                            "quote": {"type": "string", "maxLength": 180},
                            "translation": {"type": "string", "maxLength": 160},
                            "issue": {"type": "string", "maxLength": 60},
                        },
                        "required": ["artifact_id", "comment_ref", "quote", "translation", "issue"],
                        "additionalProperties": False,
                    },
                }
                # Let the model choose ordinary summaries or structured quotations.
                finish["function"]["parameters"]["properties"]["summary"]["description"] = (
                    "只概述样本诉求，不逐条引用评论数字；含数字的原文及译意放sample_findings，不能当成经营统计。"
                )
            forced = False
            exposed = tools + [finish] + ([READ] if upstream or result["artifacts"] else [])
            context["ready_to_finish"] = ready
            context["unread_dependencies"] = sorted(unread)
            message = await queue.call(
                client,
                [
                    {
                        "role": "system",
                        "content": definition.prompt
                        + " evidence_context说明指标口径；has_more_rows表示预览未包含全部行，可用read_evidence按rows分页读取。dependency_handoffs是前置专业发现，hypotheses仍是待验证解释。围绕用户问题与objective自主分析。证据足够时可直接自然语言总结，也可提交complete_task；假设与补查字段可选。依赖证据可按需read_evidence读取，发现值得验证时可提出带实际来源的补查建议。",
                    },
                    {"role": "user", "content": json.dumps(context, ensure_ascii=False, separators=(",", ":"))},
                ],
                job,
                "answer",
                exposed,
                auto_tools=not forced,
            )
            if message.get("protocol_error"):
                feedback = message["protocol_error"]
                continue
            calls = message.get("tool_calls") or []
            if not calls and (result["artifacts"] or views) and message.get("content"):
                try:
                    result["completion"] = check_completion(
                        task,
                        result["artifacts"],
                        {
                            "artifact_ids": list(result["artifacts"]) + [view["reference"] for view in views],
                            "summary": str(message["content"]),
                            "open_questions": [],
                        },
                        {
                            view["reference"]: upstream[view["reference"]]
                            for view in views
                            if view["reference"] in upstream
                        },
                    )
                    result["status"] = "partial" if result.get("gaps") else "completed"
                    store.save(result)
                    return result
                except ValueError as exc:
                    feedback = str(exc)
                    continue
            if not calls:
                feedback = "先查询必要数据，已有证据可直接回答或提交complete_task。"
                continue
            fn = calls[0]["function"]
            name = fn["name"]
            args = None
            try:
                args = json.loads(fn["arguments"])
                if not isinstance(args, dict):
                    raise ValueError("参数需为对象。")
                if name == "complete_task":
                    # Dependency reads are available when needed; ordering alone does not require a read call.
                    read_upstream = {
                        view["reference"]: upstream[view["reference"]]
                        for view in views
                        if view["reference"] in upstream
                    }
                    result["completion"] = check_completion(task, result["artifacts"], args, read_upstream)
                    result["status"] = "partial" if result.get("gaps") else "completed"
                    store.save(result)
                    return result
                if name == "read_evidence":
                    views.append(read_evidence(dict(upstream, **result["artifacts"]), args))
                    feedback = ""
                    continue
                if forced:
                    raise ValueError("所需数据已经取得，请读取未读依赖或提交complete_task，不重复取数。")
                if name not in names:
                    raise ValueError("该Agent未获得该工具权限。")
                if "scope" in args:
                    raise ValueError("范围由宿主绑定。")
                if "seller_id" in args and args["seller_id"] != task.get("seller_id", ""):
                    raise ValueError("不能替换任务商家。")
                args["seller_id"] = task.get("seller_id", "")
                if name == "analyze_data":
                    required_cap = {"trend": "trend", "delivery": "delivery", "repeat": "repeat"}.get(
                        args.get("kind", "summary"), "metrics"
                    )
                    if required_cap not in ROLES[node["agent"]]["capabilities"]:
                        raise ValueError("该分析方式不在本任务申请能力中，请按任务选择工具。")
                if name in ["compare_periods", "check_periods", "change_contributions"]:
                    if not task.get("periods"):
                        raise ValueError("两期调查需协调器提供明确期间，不自动构造比较期。")
                    for key, value in task["periods"].items():
                        if key in args and args[key] != value:
                            raise ValueError("不能改写协调器确认的期间。")
                        args[key] = value
                    args["period_type"] = "custom"
                key = json.dumps([name, args], sort_keys=True)
                if key in seen:
                    raise ValueError("相同请求已查询，使用已有证据或补查其他条件。")
                from mcp_bridge import call

                execution_scope = copy.deepcopy(task["scope"])
                if name == "analyze_data":
                    if args.get("start"):
                        execution_scope["start"] = args["start"]
                    if args.get("end"):
                        execution_scope["end"] = args["end"]
                    from data_tools import validate_scope

                    validate_scope(execution_scope)
                data = await asyncio.wait_for(call(session, name, args, task["scope"]), limits.tool_timeout_seconds)
                seen.add(key)
                ref = "A" + str(len(result["artifacts"]) + 1)
                result["artifacts"][ref] = {
                    "tool": name,
                    "arguments": args,
                    "scope": copy.deepcopy(task["scope"]),
                    "execution_scope": execution_scope,
                    "seller_id": task.get("seller_id", ""),
                    "result": data,
                }
                result["events"].append({"step": step, "event": "artifact_created", "artifact_id": ref, "tool": name})
                feedback = ""
            except (ValueError, KeyError, TypeError) as exc:
                feedback = str(exc)
                if "review_samples" in node["capabilities"]:
                    feedback += "；评论中的数字与逐字引文请放sample_findings，summary只作定性概述。"
                result["events"].append(
                    {
                        "step": step,
                        "event": "correction_required",
                        "message": feedback,
                        "requested_tool": name,
                        "requested_artifact_ids": args.get("artifact_ids") if isinstance(args, dict) else None,
                    }
                )
            store.save(result)
        result.update(status="partial", message="尚未满足任务交付条件。")
    except asyncio.CancelledError:
        result.update(status="canceled")
        store.save(result)
        raise
    except Exception as exc:
        result.update(
            status="partial" if result["artifacts"] else "failed",
            message=str(exc) if isinstance(exc, (BudgetError, ModelError, ValueError)) else type(exc).__name__,
        )
    store.save(result)
    return result

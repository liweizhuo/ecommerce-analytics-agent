"""Independent bounded tool loop with explicit evidence-backed completion."""

import asyncio
import copy
import json
import time
import uuid

from assistant_policy import AssistantLimits
from execution_limits import current_limits, investigation_limits
from llm_runtime import ROOT, BudgetError, GuardedClient, ModelError, UsageStore, read_policy, read_settings
from mcp_bridge import call, connect, model_tools
from tool_protocol import ToolBatchQueue

from .completion import validate_completion
from .task_store import TaskStore

COMPLETE = {
    "type": "function",
    "function": {
        "name": "complete_task",
        "description": "提交核验后的证据引用；必须覆盖任务所需成果并通过对象、范围和对账检查才能结束。",
        "parameters": {
            "type": "object",
            "properties": {"artifact_ids": {"type": "array", "items": {"type": "string"}}},
            "required": ["artifact_ids"],
            "additionalProperties": False,
        },
    },
}


@investigation_limits
async def run_agent(definition, task, *, client=None, usage=None, store=None, job=None):
    from change_analysis import DIMENSIONS
    from data_tools import validate_scope
    from period_analysis import _dates

    task = copy.deepcopy(task)
    validate_scope(task["scope"])
    performance = task.get("task_type") == "performance"
    if performance:
        import re

        if not re.fullmatch("[0-9a-f]{32}", task.get("seller_id", "")):
            raise ValueError("表现任务必须绑定真实商家。")
        if task.get("metric") != "orders":
            raise ValueError("当前表现任务仅支持订单指标。")
    else:
        for prefix in ["current", "reference"]:
            _dates(task[prefix + "_start"], task[prefix + "_end"])
        if (
            task.get("metric") not in ["orders", "delivered_item_value"]
            or not task.get("dimensions")
            or not set(task["dimensions"]) <= DIMENSIONS
        ):
            raise ValueError("任务指标或维度无效。")
    if not isinstance(task.get("question"), str) or not 1 <= len(task["question"]) <= 600:
        raise ValueError("任务需要明确问题。")
    usage = usage or UsageStore()
    store = store or TaskStore(ROOT / "data/database/agent_tasks.sqlite")
    limits = current_limits()
    policy = AssistantLimits.from_policy(read_policy()).runtime_policy(read_policy())
    client = client or GuardedClient(read_settings(), policy, usage)
    job = job or usage.job("agent-runtime-v1")
    result = {
        "task_id": uuid.uuid4().hex,
        "agent": definition.name,
        "status": "running",
        "task": task,
        "artifacts": {},
        "events": [],
        "completion": None,
    }
    store.save(result)
    started = time.monotonic()
    seen = set()
    feedback = ""
    try:
        async with connect() as session:
            available = await model_tools(session)
            names = {t["function"]["name"] for t in available}
            if set(definition.tools) - names:
                raise ValueError("定义引用了不存在的MCP工具。")
            tools = [t for t in available if t["function"]["name"] in definition.tools] + [COMPLETE]
            queue = ToolBatchQueue()
            while queue.has_work(limits.worker_steps):
                step = queue.step if queue.pending else queue.decisions
                if time.monotonic() - started > limits.agent_timeout_seconds:
                    raise BudgetError("调查达到时间保护，保留已取得证据。")
                context = {
                    "task": task,
                    "artifacts": {
                        key: {"tool": a["tool"], "result": a["result"]} for key, a in result["artifacts"].items()
                    },
                    "feedback": feedback,
                }
                step_tools = tools
                if performance:
                    used = {a["tool"] for a in result["artifacts"].values()}
                    step_tools = [
                        tool
                        for tool in tools
                        if tool["function"]["name"] == "complete_task" or tool["function"]["name"] not in used
                    ]
                msg = await queue.call(
                    client,
                    [
                        {"role": "system", "content": definition.prompt},
                        {"role": "user", "content": json.dumps(context, ensure_ascii=False, separators=(",", ":"))},
                    ],
                    job,
                    "answer",
                    step_tools,
                    auto_tools=True,
                )
                if msg.get("protocol_error"):
                    feedback = msg["protocol_error"]
                    continue
                calls = msg.get("tool_calls") or []
                if not calls:
                    if result["artifacts"] and str(msg.get("content") or "").strip():
                        result["completion"] = validate_completion(
                            task, result["artifacts"], {"artifact_ids": list(result["artifacts"])}
                        )
                        result["analysis"] = str(msg["content"])
                        result["status"] = "completed"
                        store.save(result)
                        break
                    feedback = "尚无本任务数据，请先查询；已有证据可直接自然语言总结，也可调用complete_task。"
                    result["events"].append({"step": step, "event": "completion_required"})
                    store.save(result)
                    continue
                fn = calls[0]["function"]
                name = fn["name"]
                try:
                    args = json.loads(fn["arguments"])
                    if not isinstance(args, dict):
                        raise ValueError("工具参数必须是对象。")
                    if name == "complete_task":
                        result["completion"] = validate_completion(task, result["artifacts"], args)
                        result["status"] = "completed"
                        store.save(result)
                        break
                    if name not in definition.tools:
                        raise ValueError("Agent未获该工具权限。")
                    allowed = (
                        {"seller_profile", "seller_peers"}
                        if performance
                        else {"compare_periods", "change_contributions"}
                    )
                    if name not in allowed:
                        raise ValueError("工具不适合当前任务类型。")
                    if "scope" in args:
                        raise ValueError("scope由宿主注入。")
                    if "seller_id" in args and args["seller_id"] != task.get("seller_id", ""):
                        raise ValueError("不得切换商家。")
                    args["seller_id"] = task.get("seller_id", "")
                    if performance and name == "seller_peers":
                        if "comparison_seller_id" in args and args["comparison_seller_id"] != task.get(
                            "comparison_seller_id", ""
                        ):
                            raise ValueError("不得改写指定对照商家。")
                        args["comparison_seller_id"] = task.get("comparison_seller_id", "")
                    if not performance:
                        for key in ["current_start", "current_end", "reference_start", "reference_end"]:
                            if key in args and args[key] != task[key]:
                                raise ValueError("不得改写用户指定期间。")
                            args[key] = task[key]
                        args["period_type"] = "custom"
                        if name == "change_contributions":
                            if args.get("metric", task["metric"]) != task["metric"]:
                                raise ValueError("不得切换指标。")
                            args["metric"] = task["metric"]
                            if args.get("dimension") not in task["dimensions"]:
                                raise ValueError("请选择任务中明确的维度。")
                    identity = json.dumps([name, args], sort_keys=True)
                    if identity in seen:
                        raise ValueError("同参数已查过，请使用已有证据，不重复查询。")
                    data = await asyncio.wait_for(
                        call(session, name, args, task["scope"]), timeout=limits.tool_timeout_seconds
                    )
                    seen.add(identity)
                    key = "A" + str(len(result["artifacts"]) + 1)
                    result["artifacts"][key] = {
                        "artifact_id": key,
                        "tool": name,
                        "arguments": args,
                        "scope": task["scope"],
                        "result": data,
                    }
                    result["events"].append(
                        {"step": step, "event": "artifact_created", "artifact_id": key, "tool": name}
                    )
                    feedback = ""
                    if performance and (
                        not data.get("available") or name == "seller_peers" and not data.get("peer_count")
                    ):
                        result["status"] = "partial"
                        result["message"] = data.get("message", "缺少有效对照，仅保留本商家事实。")
                        feedback = result["message"]
                except (ValueError, KeyError, TypeError) as exc:
                    feedback = str(exc)
                    result["events"].append({"step": step, "event": "correction_required", "message": feedback})
                store.save(result)
            else:
                result["status"] = "partial"
                result["message"] = "本轮执行结束，已保留可核对数据。"
    except asyncio.CancelledError:
        result["status"] = "canceled"
        store.save(result)
        raise
    except Exception as exc:
        while getattr(exc, "exceptions", None) and len(exc.exceptions) == 1:
            exc = exc.exceptions[0]
        result["status"] = "partial" if result["artifacts"] else "failed"
        result["message"] = (
            str(exc) if isinstance(exc, (ValueError, BudgetError, ModelError, TimeoutError)) else type(exc).__name__
        )
    result["usage"] = usage.job_usage(job)
    result["elapsed_seconds"] = round(time.monotonic() - started, 2)
    store.save(result)
    return result

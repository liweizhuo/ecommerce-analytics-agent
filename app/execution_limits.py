"""自动场景档位：阈值只从配置加载；范围、权限、只读和证据校验不随档位放宽。"""

import contextvars
import hashlib
import json
import os
from contextlib import contextmanager
from dataclasses import dataclass, fields
from functools import wraps
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_CONTEXT = contextvars.ContextVar("olist_execution_limits", default=None)


@dataclass(frozen=True)
class ExecutionLimits:
    input_bytes: int
    sql_rows: int
    sql_timeout_seconds: int
    sql_max_chars: int
    worker_steps: int
    tools_per_step: int
    max_decisions: int
    max_calls: int
    question_tokens: int
    summary_reserve_tokens: int
    answer_tokens: int
    summary_tokens: int
    agent_timeout_seconds: int
    tool_timeout_seconds: int
    sql_memory_mb: int
    sql_threads: int


def read_limits_config():
    path = Path(os.environ.get("OLIST_AGENT_LIMITS_FILE", ROOT / "configs/agent_limits.json"))
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if set(data["profiles"]) != {"interactive", "investigation"}:
        raise ValueError("执行档位必须完整包含interactive和investigation")
    required = {field.name for field in fields(ExecutionLimits)}
    for name, raw in data["profiles"].items():
        if set(raw) - {"_notes"} != required or set(raw.get("_notes", {})) != required:
            raise ValueError("执行档位缺少阈值或注释：" + name)
        if any(type(raw[key]) is not int or raw[key] <= 0 for key in required):
            raise ValueError("所有执行阈值必须为正整数")
        if raw["summary_reserve_tokens"] >= raw["question_tokens"]:
            raise ValueError("总结预留必须小于单题预算")
        if raw["worker_steps"] > raw["max_calls"]:
            raise ValueError("Worker步数不能超过同题模型调用上限")
        if any(not raw["_notes"][key].get(k) for key in required for k in ["why", "risk"]):
            raise ValueError("阈值必须说明设置原因与放宽风险")
    if not all(
        isinstance(data["routing"].get(key), list) and all(isinstance(v, str) for v in data["routing"][key])
        for key in ["investigation_terms", "investigation_tools"]
    ):
        raise ValueError("自动路由规则必须为字符串列表")
    if type(data["routing"].get("followup_with_entities")) is not bool:
        raise ValueError("候选续问自动深档规则必须为布尔值")
    repairs = data.get("answer_repair", {})
    if set(repairs) != set(data["profiles"]):
        raise ValueError("各档位需要明确局部修正上限")
    if any(
        type(value.get("max_attempts")) is not int
        or value["max_attempts"] < 0
        or not value.get("why")
        or not value.get("risk")
        for value in repairs.values()
    ):
        raise ValueError("局部修正次数必须为非负整数，并说明原因与风险")
    workflow = data.get("investigation_workflow", {})
    if (
        type(workflow.get("max_followup_rounds")) is not int
        or workflow["max_followup_rounds"] < 0
        or not workflow.get("why")
        or not workflow.get("risk")
    ):
        raise ValueError("补查轮数必须为非负整数，并说明原因与风险")
    return data


def answer_repair_attempts():
    profile, config = _CONTEXT.get() or ("interactive", read_limits_config())
    return config["answer_repair"][profile]["max_attempts"]


def investigation_followup_rounds():
    config = _CONTEXT.get()[1] if _CONTEXT.get() else read_limits_config()
    return config["investigation_workflow"]["max_followup_rounds"]


def select_profile(question="", state=None, config=None):
    config = config or read_limits_config()
    if config["routing"]["followup_with_entities"] and (state or {}).get("entity_context", {}).get("objects"):
        return "investigation"
    text = question.lower()
    return (
        "investigation"
        if any(term.lower() in text for term in config["routing"]["investigation_terms"])
        else "interactive"
    )


@contextmanager
def execution_scope(profile, config=None):
    config = config or read_limits_config()
    if profile not in config["profiles"]:
        raise ValueError("未知执行档位")
    token = _CONTEXT.set((profile, config))
    try:
        yield current_limits()
    finally:
        _CONTEXT.reset(token)


def current_profile():
    return _CONTEXT.get()[0] if _CONTEXT.get() else "interactive"


def current_limits():
    profile, config = _CONTEXT.get() or ("interactive", read_limits_config())
    return ExecutionLimits(**{k: v for k, v in config["profiles"][profile].items() if k != "_notes"})


def configuration_fingerprint():
    config = _CONTEXT.get()[1] if _CONTEXT.get() else read_limits_config()
    return hashlib.sha256(json.dumps(config, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def promote_for_tool(name):
    profile, config = _CONTEXT.get() or ("interactive", read_limits_config())
    if name in config["routing"]["investigation_tools"] and profile != "investigation":
        _CONTEXT.set(("investigation", config))
        return True
    return False


def request_limits(function):
    @wraps(function)
    async def wrapped(question, state, **kwargs):
        config = read_limits_config()
        with execution_scope(select_profile(question, state, config), config):
            return await function(question, state, **kwargs)

    return wrapped


def investigation_limits(function):
    @wraps(function)
    async def wrapped(*args, **kwargs):
        context = _CONTEXT.get()
        with execution_scope("investigation", context[1] if context else None):
            return await function(*args, **kwargs)

    return wrapped

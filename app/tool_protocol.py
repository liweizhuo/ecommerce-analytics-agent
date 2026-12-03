"""解析模型工具调用的传输格式，不判断用户业务意图。"""

import asyncio
import copy
import json
from collections import deque

from execution_limits import current_limits
from framework_runtime import invoke_model


def parse_tool_requests(message, allowed_names, max_calls=None):
    """完整验证整批再执行；控制/结束动作不得与依赖它的读取混在同一批。"""
    if message.get("protocol_error"):
        raise ValueError(message["protocol_error"])
    calls = message.get("tool_calls") or []
    if not calls:
        return []
    maximum = current_limits().tools_per_step if max_calls is None else max_calls
    if not isinstance(calls, list) or len(calls) > maximum:
        raise ValueError(f"当前场景每步最多允许{maximum}个工具调用。")
    parsed = []
    for call in calls:
        function = call.get("function", {}) if isinstance(call, dict) else {}
        if not isinstance(function, dict):
            raise ValueError("工具调用必须包含有效的 function 对象。")
        name = function.get("name")
        if not isinstance(name, str) or name not in allowed_names:
            raise ValueError("请选择本轮实际提供的工具，不要调用隐藏或不存在的入口。")
        raw = function.get("arguments")
        try:
            arguments = json.loads(raw) if isinstance(raw, str) else raw
        except json.JSONDecodeError as exc:
            raise ValueError("工具参数不是有效 JSON，请修正参数后继续。") from exc
        if not isinstance(arguments, dict):
            raise ValueError("工具参数必须是 JSON 对象。")
        parsed.append((name, arguments))
    if len(parsed) > 1 and any(
        name in {"change_context", "plan_analysis", "complete_task"} or name.startswith("delegate_")
        for name, _ in parsed
    ):
        raise ValueError("上下文切换、规划、委派或结束动作必须单独提交，避免批内依赖混用。")
    return parsed


def parse_tool_request(message, allowed_names):
    """兼容单个调用的消费者；真实批次由ToolBatchQueue按场景拆成独立可审计执行。"""
    parsed = parse_tool_requests(message, allowed_names)
    if len(parsed) > 1:
        raise ValueError("批量调用应由执行队列逐个处理。")
    return parsed[0] if parsed else None


class ToolBatchQueue:
    """一轮模型决策可返回多个只读调用；每个调用仍走原来的权限/范围/证据路径。"""

    def __init__(self):
        self.pending = deque()
        self.decisions = 0

    def has_work(self, maximum):
        return bool(self.pending) or self.decisions < maximum

    @property
    def step(self):
        return self.decisions - 1

    async def call(self, client, messages, job, phase, tools=None, **kwargs):
        if self.pending:
            return self.pending.popleft()
        self.decisions += 1
        result = await asyncio.to_thread(invoke_model, client, messages, job, phase, tools, **kwargs)
        message = result["choices"][0]["message"]
        try:
            parsed = parse_tool_requests(message, {tool["function"]["name"] for tool in tools or []})
        except ValueError as exc:
            return {"protocol_error": str(exc)}
        if not parsed:
            return message
        for call in message["tool_calls"]:
            single = copy.deepcopy(message)
            single["tool_calls"] = [call]
            self.pending.append(single)
        return self.pending.popleft()

"""协调器的工具目录与当前可调用集合。

发现到工具不等于本轮已向模型开放。先构造兼容目录，再按当前实体绑定过滤无效入口；
只隐藏无法正确执行的入口，不按自然语言关键词剥夺模型的查数或分工选择。
"""

import copy

from agent_runtime.chat_bridge import delegation_tool as business_tool
from conversation_context import planning_tool
from investigation.bridge import delegation_tool as investigation_tool
from specialist_agents import delegation_tools

PERFORMANCE_TOOL = {
    "type": "function",
    "function": {
        "name": "delegate_seller_performance",
        "description": "调查已绑定商家的订单构成、观察买家和同类对照；不需要两个期间。",
        "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
    },
}


CALCULATION_TOOL = {
    "type": "function",
    "function": {
        "name": "calculate_evidence",
        "description": "引用本轮真实证据编号及数值路径计算差值、比值或已核对的构成占比；自动核对单位、粒度和范围，不接收模型编造的原始数值。",
        "parameters": {
            "type": "object",
            "properties": {
                "left_source": {"type": "string"},
                "right_source": {"type": "string"},
                "left_path": {"type": "array", "items": {"anyOf": [{"type": "string"}, {"type": "integer"}]}},
                "right_path": {"type": "array", "items": {"anyOf": [{"type": "string"}, {"type": "integer"}]}},
                "operation": {"type": "string", "enum": ["difference", "ratio", "share"]},
            },
            "required": ["left_source", "left_path", "right_source", "right_path", "operation"],
            "additionalProperties": False,
        },
    },
}


def coordinator_tools(local_tools):
    """复制真实 MCP 定义，加入宿主的规划与委派入口，避免修改发现结果。"""
    native = [
        t
        for t in local_tools
        if t["function"]["name"] not in {"check_periods", "change_contributions", "seller_profile", "seller_peers"}
    ]
    return copy.deepcopy(
        native
        + delegation_tools()
        + [business_tool(), PERFORMANCE_TOOL, planning_tool(), investigation_tool(), CALCULATION_TOOL]
    )


def select_active_tools(tools, seller_id):
    """单商家调查先有真实绑定；群体调查仍可用批量 MCP、SQL 或业务 Agent。"""
    # Planning has its own phase; executable specialist aliases remain available.
    hidden = set()
    if not seller_id:
        hidden.add("delegate_seller_performance")
    return [t for t in tools if t["function"]["name"] not in hidden]

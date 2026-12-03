"""LangChain 模型/工具适配与 LangGraph 任务图；沿用现有计费、MCP 和证据合同。"""

import asyncio
import copy
import operator
from typing import Annotated, Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, convert_to_messages, convert_to_openai_messages
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import StructuredTool
from langchain_core.utils.function_calling import convert_to_openai_tool
from langgraph.graph import END, START, StateGraph
from langsmith.run_helpers import tracing_context
from pydantic import Field
from typing_extensions import TypedDict


class BudgetedChatModel(BaseChatModel):
    """把现有 GuardedClient 适配为 ChatModel，不重复请求、重试或记录用量。"""

    client: Any = Field(exclude=True)
    job: str
    phase: str = "answer"

    @property
    def _llm_type(self):
        return "olist-budgeted-chat"

    def bind_tools(self, tools, **kwargs):
        """标准 LangChain 工具绑定；工具选择仍由既有服务商协议处理。"""
        return self.bind(tools=[convert_to_openai_tool(tool) for tool in tools], auto_tools=True, **kwargs)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        wire = kwargs.pop("wire_messages", None)
        wire = wire if wire is not None else convert_to_openai_messages(messages)
        # Transport-level details stay untouched: malformed calls are handled by the
        # existing protocol validator, rather than silently normalized or dropped here.
        raw = self.client.call(
            wire, self.job, self.phase, kwargs.get("tools"), auto_tools=kwargs.get("auto_tools", False)
        )
        content = raw["choices"][0]["message"].get("content") or ""
        return ChatResult(
            generations=[
                ChatGeneration(
                    message=AIMessage(
                        content=content,
                        additional_kwargs={"tool_calls": raw["choices"][0]["message"].get("tool_calls", [])},
                    ),
                    generation_info={"wire_response": raw},
                )
            ]
        )


def invoke_model(client, messages, job, phase, tools=None, **kwargs):
    """LangChain 管理模型生命周期；原响应保留供现有队列验证，不启用云追踪。"""
    model = BudgetedChatModel(client=client, job=job, phase=phase, cache=False)
    with tracing_context(enabled=False):
        output = model.generate([convert_to_messages(messages)], wire_messages=messages, tools=tools, **kwargs)
    return output.generations[0][0].generation_info["wire_response"]


def mcp_tool(session, name, schema, description, scope, execute):
    """宿主闭包绑定范围；模型只看业务参数，工具仍通过真实 MCP 连接执行。"""

    async def invoke(**arguments):
        return await execute(session, name, arguments, copy.deepcopy(scope))

    return StructuredTool(name=name, description=description or name, args_schema=schema, coroutine=invoke)


def merge_nodes(left, right):
    return {**left, **right}


class InvestigationState(TypedDict):
    nodes: Annotated[dict, merge_nodes]
    events: Annotated[list, operator.add]


def build_task_graph(nodes, execute):
    """每个业务任务是真实图节点；多前置边构成屏障，并行结果经 reducer 合并。"""
    graph = StateGraph(InvestigationState)
    semaphore = asyncio.Semaphore(2)

    def task_node(node):
        async def run(state):
            try:
                async with semaphore:
                    outcome = await execute(node, state)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                outcome = {"status": "failed", "artifacts": {}, "message": type(exc).__name__}
            return {
                "nodes": {node["id"]: outcome},
                "events": [{"node": node["id"], "event": "started"}, {"node": node["id"], "event": outcome["status"]}],
            }

        return run

    dependents = {dependency for node in nodes for dependency in node["depends_on"]}
    for node in nodes:
        name = "task_" + node["id"]
        graph.add_node(name, task_node(node))
        dependencies = ["task_" + dep for dep in node["depends_on"]]
        graph.add_edge(dependencies, name) if dependencies else graph.add_edge(START, name)
        if node["id"] not in dependents:
            graph.add_edge(name, END)
    return graph.compile()


class TurnState(TypedDict, total=False):
    conversation: dict
    response: dict
    route: str
    direct: dict | None
    request_fingerprint: str
    steps: Annotated[list, operator.add]


def build_turn_graph(prepare, direct, investigate, *, checkpointer=None):
    """问答主路由：范围与对象准备后，只执行适用路径；业务调查使用子任务图。"""
    graph = StateGraph(TurnState)

    def traced(name, action):
        async def run(state):
            delta = await action(state)
            return {**delta, "steps": [name]}

        return run

    def finish(state):
        return {"steps": ["finish"]}

    graph.add_node("prepare", traced("prepare", prepare))
    graph.add_node("direct", traced("direct", direct))
    graph.add_node("investigate", traced("investigate", investigate))
    graph.add_node("finish", finish)
    graph.add_edge(START, "prepare")
    graph.add_conditional_edges(
        "prepare", lambda state: state["route"], {"direct": "direct", "investigate": "investigate", "clarify": "finish"}
    )
    graph.add_edge("direct", "finish")
    graph.add_edge("investigate", "finish")
    graph.add_edge("finish", END)
    return graph.compile(checkpointer=checkpointer)

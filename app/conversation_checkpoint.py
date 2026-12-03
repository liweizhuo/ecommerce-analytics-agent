"""按请求持久化主图；完成结果可重放，中断的计费节点不自动重跑。"""

import copy
import hashlib
import json
from contextlib import aclosing, contextmanager
from contextvars import ContextVar
from pathlib import Path

from framework_runtime import build_turn_graph
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langsmith.run_helpers import tracing_context

_REQUEST = ContextVar("olist_checkpoint_request", default=None)


@contextmanager
def checkpoint_request(path, thread_id, request_id, fingerprint):
    token = _REQUEST.set((Path(path), thread_id, request_id, fingerprint))
    try:
        yield
    finally:
        _REQUEST.reset(token)


async def invoke_turn(prepare, direct, investigate, inputs):
    request = _REQUEST.get()
    if request is None:
        return await build_turn_graph(prepare, direct, investigate).ainvoke(inputs)
    path, thread_id, request_id, fingerprint = request
    path.parent.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(json.dumps(["memory-v33", thread_id, request_id]).encode()).hexdigest()
    config = {"configurable": {"thread_id": key}, "metadata": {"conversation_id": thread_id, "request_id": request_id}}
    async with AsyncSqliteSaver.from_conn_string(str(path)) as saver:
        graph = build_turn_graph(prepare, direct, investigate, checkpointer=saver)
        snapshot = await graph.aget_state(config)
        if snapshot.values:
            if snapshot.values.get("request_fingerprint") != fingerprint:
                raise ValueError("同一请求编号不能用于不同问题或范围。")
            if not snapshot.next and "finish" in snapshot.values.get("steps", []):
                result = copy.deepcopy(snapshot.values)
                result["response"].update(tokens=0, unconfirmed_tokens=0, checkpoint_replay=True)
                return result
            # A tool/API call may have completed before the graph wrote its next
            # checkpoint. Resuming it blindly could charge the user twice.
            raise ValueError("上次请求中断，已保留完成节点；请发起新问题继续，不自动重跑可能已计费步骤。")
        with tracing_context(enabled=False):
            return await graph.ainvoke({**inputs, "request_fingerprint": fingerprint}, config=config)


async def recover_completed(path, thread_id):
    """恢复已完成但尚未写入会话的结果；不调用图节点或模型。"""
    from conversation_memory import memory_limits

    path = Path(path)
    if not path.exists():
        return None
    async with AsyncSqliteSaver.from_conn_string(str(path)) as saver:
        async with aclosing(
            saver.alist(None, filter={"conversation_id": thread_id}, limit=memory_limits()["checkpoint_scan_limit"])
        ) as records:
            async for item in records:
                values = item.checkpoint.get("channel_values", {})
                if "finish" in values.get("steps", []) and values.get("response"):
                    result = copy.deepcopy(values)
                    result["request_id"] = item.metadata.get("request_id")
                    return result
    return None

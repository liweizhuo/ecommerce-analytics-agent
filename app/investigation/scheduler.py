import asyncio
import copy
import uuid

from agent_runtime.task_store import TaskStore
from execution_limits import investigation_limits
from framework_runtime import build_task_graph
from langsmith.run_helpers import tracing_context
from llm_runtime import ROOT

from .contracts import condition_matches, validate_plan
from .worker import run_worker


@investigation_limits
async def execute_plan(
    arguments,
    *,
    question,
    scope,
    seller_id,
    session,
    local_tools,
    client,
    job,
    store=None,
    business=None,
    prior_artifacts=None,
):
    """执行有向无环任务图：独立节点并行、依赖节点等真实成果；各节点共享同一个计费 job。"""
    from data_tools import validate_scope

    scope = validate_scope(scope)
    plan = validate_plan(arguments)
    store = store or TaskStore(ROOT / "data/database/agent_tasks.sqlite")
    if business is None:
        from mcp_bridge import call

        metadata = await call(session, "describe_data", {}, scope)
        business = {key: metadata[key] for key in ["definitions", "sql_tables"]}
    result = {
        "task_id": uuid.uuid4().hex,
        "status": "running",
        "question": question,
        "scope": copy.deepcopy(scope),
        "seller_id": seller_id,
        "plan": plan,
        "nodes": {},
        "events": [],
        "artifacts": {},
        "gaps": [],
    }
    store.save(result)
    result["engine"] = "langgraph"

    def ancestor_ids(node):
        # Evidence can pass through a synthesis-only node without making it the owner.
        known = {item["id"]: item for item in plan["nodes"]}
        ancestors = set()
        pending = list(node["depends_on"])
        while pending:
            ident = pending.pop()
            if ident not in ancestors:
                ancestors.add(ident)
                pending.extend(known[ident]["depends_on"])
        return ancestors

    async def launch(node, graph_state):
        completed = graph_state["nodes"]
        deps = [completed[dep] for dep in node["depends_on"]]
        if any(not dep.get("artifacts") and dep["status"] != "completed" for dep in deps):
            return {
                "status": "skipped_dependency",
                "artifacts": {},
                "message": "前置任务未取得所需交付。",
                "gaps": [{"gap": "依赖任务未完成"}],
            }
        condition = node.get("when")
        if condition:
            matches = condition_matches(condition, completed[condition["node"]].get("artifacts", {}))
            if matches is not True:
                return {
                    "status": "skipped_condition" if matches is False else "needs_data",
                    "artifacts": {},
                    "gaps": [] if matches is False else [{"gap": "条件所需证据字段缺失"}],
                }
        upstream = copy.deepcopy(prior_artifacts or {})
        upstream.update(
            {
                dep + "/" + key: artifact
                for dep in sorted(ancestor_ids(node))
                for key, artifact in completed[dep].get("artifacts", {}).items()
            }
        )
        node_scope = dict(scope, **node.get("window", {}))
        node_scope = validate_scope(node_scope)
        targets = copy.deepcopy(business.get("selected_entities") or business.get("selected_sellers") or [])
        if seller_id:
            targets = [{"entity_type": "seller", "entity_id": seller_id, "seller_id": seller_id}]
        from .handoff import model_handoff

        # Transfer professional findings as well as raw tables. Only actual ancestor
        # references survive; unsupported source IDs never acquire a new citation.
        dependency_handoffs = {
            ident: model_handoff(completed[ident]["handoff"], {ref: ref for ref in upstream})
            for ident in node["depends_on"]
            if completed[ident].get("handoff")
        }
        task = {
            "parent_id": result["task_id"],
            "question": question,
            "targets": targets,
            "dependency_handoffs": dependency_handoffs,
            "scope": copy.deepcopy(node_scope),
            "parent_scope": copy.deepcopy(scope),
            "seller_id": seller_id,
            "periods": plan["periods"],
            "node": node,
            "business": business,
        }
        return await run_worker(
            task, session=session, local_tools=local_tools, client=client, job=job, store=store, upstream=upstream
        )

    try:
        graph = build_task_graph(plan["nodes"], launch)
        with tracing_context(enabled=False):
            async for update in graph.astream({"nodes": {}, "events": []}, stream_mode="updates"):
                for delta in update.values():
                    result["nodes"].update(delta.get("nodes", {}))
                    result["events"].extend(delta.get("events", []))
                    for ident, outcome in delta.get("nodes", {}).items():
                        for ref, artifact in outcome.get("artifacts", {}).items():
                            result["artifacts"][ident + "/" + ref] = artifact
                        result["gaps"].extend(dict(gap, node=ident) for gap in outcome.get("gaps", []))
                        if outcome["status"] not in [
                            "completed",
                            "needs_data",
                            "skipped_condition",
                        ] and not outcome.get("gaps"):
                            result["gaps"].append({"node": ident, "gap": outcome.get("message", "未完成")})
                    store.save(result)
        result["status"] = (
            "completed"
            if all(n["status"] in ["completed", "skipped_condition"] for n in result["nodes"].values())
            else "partial"
        )
    except asyncio.CancelledError:
        result["status"] = "canceled"
        store.save(result)
        raise
    except Exception as exc:
        result.update(status="partial" if result["artifacts"] else "failed", message=type(exc).__name__)
    store.save(result)
    return result

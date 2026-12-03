"""调查编排合同：补查按实际建议触发，本轮证据隔离，离线替身不访问模型。"""

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

SCOPE = {"start": "2017-01-01", "end": "2017-12-31", "category": "全部", "state": "全部", "min_orders": 100}
NODE = {
    "id": "supply",
    "agent": "supply",
    "objective": "核查商品结构",
    "depends_on": [],
    "capabilities": ["metrics"],
    "evidence": ["summary"],
}
ARTIFACT = {"result": {"orders": 12}, "scope": SCOPE, "seller_id": "", "tool": "analyze_data", "arguments": {}}


def outcome(node, followups=None):
    return {
        "task_id": "offline-" + node["id"],
        "plan": {"nodes": [node], "periods": None},
        "status": "completed",
        "nodes": {
            node["id"]: {
                "status": "completed",
                "agent": node["agent"],
                "artifacts": {"A1": ARTIFACT},
                "completion": {
                    "artifact_ids": ["A1"],
                    "summary": "已核查商品结构。",
                    "open_questions": [],
                    "suggested_followups": followups or [],
                },
            }
        },
        "artifacts": {node["id"] + "/A1": ARTIFACT},
        "gaps": [],
        "events": [],
    }


def test_handoff_with_no_new_observations_has_no_findings_or_sources():
    from investigation.handoff import build_handoff

    result = build_handoff(
        NODE,
        {"status": "needs_data", "artifacts": {}, "completion": {"summary": "旧结论", "artifact_ids": ["old/A1"]}},
        {"old/A1": ARTIFACT},
    )
    assert result["source_ids"] == [] and result["findings"] == []


def test_workflow_executes_grounded_followup_once_and_preserves_all_sources():
    from investigation.workflow import run_workflow

    suggestion = {
        "agent": "operations",
        "objective": "比较商品集中度",
        "capabilities": ["metrics"],
        "evidence": ["summary"],
        "reason": "当前商品结构值得进一步对照",
        "source_ids": ["A1"],
    }
    calls = []

    async def execute(plan, prior):
        calls.append((plan, prior))
        return outcome(plan["nodes"][0], [suggestion] if len(calls) == 1 else [])

    async def compose(result):
        return list(result["artifacts"])

    result, delivery = asyncio.run(
        run_workflow({"nodes": [NODE]}, execute=execute, compose=compose, max_followup_rounds=1)
    )
    assert len(calls) == 2 and calls[1][1] == {"supply/A1": ARTIFACT}
    assert len(delivery) == 2 and len(result["plan"]["nodes"]) == 2
    assert result["workflow"]["steps"] == ["plan", "execute", "assess", "execute", "assess", "compose", "validate"]


def test_unavailable_capability_is_gap_not_an_infinite_retry():
    from investigation.workflow import run_workflow

    calls = []

    async def execute(plan, prior):
        calls.append(1)
        r = outcome(NODE)
        r.update(status="partial", gaps=[{"gap": "没有天气数据"}])
        return r

    async def compose(result):
        return "仍可分析已有数据"

    result, answer = asyncio.run(
        run_workflow({"nodes": [NODE]}, execute=execute, compose=compose, max_followup_rounds=2)
    )
    assert len(calls) == 1 and answer and result["gaps"]


def test_unknown_followup_source_never_triggers_new_execution():
    from investigation.workflow import run_workflow

    async def execute(plan, prior):
        return outcome(
            NODE,
            [
                {
                    "agent": "operations",
                    "objective": "check",
                    "capabilities": ["metrics"],
                    "evidence": ["summary"],
                    "reason": "check",
                    "source_ids": ["old/A99"],
                }
            ],
        )

    async def compose(result):
        return "保留分析"

    result, answer = asyncio.run(
        run_workflow({"nodes": [NODE]}, execute=execute, compose=compose, max_followup_rounds=1)
    )
    assert len(result["workflow"]["round_task_ids"]) == 1
    assert result["workflow"]["rejected_followups"]


def test_hypotheses_remain_labelled_and_are_not_promoted_to_facts():
    from investigation.handoff import build_handoff

    r = outcome(NODE)["nodes"]["supply"]
    r["completion"]["hypotheses"] = ["可能与商品结构有关"]
    handoff = build_handoff(NODE, r)
    assert handoff["hypotheses"][0]["status"] == "hypothesis"
    assert handoff["source_ids"] == ["supply/A1"]


def test_followup_failure_preserves_first_round_for_composition():
    from investigation.workflow import run_workflow

    calls = []
    suggestion = {
        "agent": "operations",
        "objective": "比较商品集中度",
        "capabilities": ["metrics"],
        "evidence": ["summary"],
        "reason": "进一步比较",
        "source_ids": ["A1"],
    }

    async def execute(plan, prior):
        calls.append(1)
        if len(calls) > 1:
            raise RuntimeError("offline followup failure")
        return outcome(NODE, [suggestion])

    async def compose(result):
        return list(result["artifacts"])

    result, answer = asyncio.run(
        run_workflow({"nodes": [NODE]}, execute=execute, compose=compose, max_followup_rounds=1)
    )
    assert answer == ["supply/A1"] and result["status"] == "partial"
    assert result["gaps"]


def test_followup_limit_zero_defers_without_erasing_findings():
    from investigation.workflow import run_workflow

    suggestion = {
        "agent": "operations",
        "objective": "比较商品集中度",
        "capabilities": ["metrics"],
        "evidence": ["summary"],
        "reason": "进一步比较",
        "source_ids": ["A1"],
    }

    async def execute(plan, prior):
        return outcome(NODE, [suggestion])

    async def compose(result):
        return list(result["artifacts"])

    result, answer = asyncio.run(
        run_workflow({"nodes": [NODE]}, execute=execute, compose=compose, max_followup_rounds=0)
    )
    assert len(result["workflow"]["round_task_ids"]) == 1
    assert result["workflow"]["deferred_tasks"] and answer


def test_model_handoff_maps_only_real_sources():
    from investigation.handoff import model_handoff

    handoff = {"findings": [{"text": "检查结果", "source_ids": ["node/A1", "unknown/A2"]}]}
    mapped = model_handoff(handoff, {"node/A1": "T2"})
    assert mapped["findings"][0]["source_ids"] == ["T2"]
    assert handoff["findings"][0]["source_ids"] == ["node/A1", "unknown/A2"]


def test_real_worker_followup_uses_same_job_and_current_round_evidence(tmp_path):
    import json

    from agent_runtime.task_store import TaskStore
    from investigation.scheduler import execute_plan
    from investigation.workflow import run_workflow
    from mcp_bridge import connect, model_tools

    jobs = []

    class Worker:
        def call(self, messages, job, *args, **kwargs):
            jobs.append(job)
            context = json.loads(messages[1]["content"])
            if not context["observations"]:
                name, arguments = "analyze_data", {"kind": "summary"}
            else:
                name = "complete_task"
                arguments = {
                    "artifact_ids": ["A1"],
                    "summary": "已取得经营数据，继续核查结构。",
                    "open_questions": [],
                    "hypotheses": ["可能与成交结构有关"],
                }
                if context["task"] == NODE["objective"]:
                    arguments["suggested_followups"] = [
                        {
                            "agent": "operations",
                            "objective": "核查经营构成",
                            "capabilities": ["metrics"],
                            "evidence": ["summary"],
                            "reason": "根据当前经营数据补充对照",
                            "source_ids": ["A1"],
                        }
                    ]
            return {
                "choices": [
                    {
                        "message": {
                            "tool_calls": [
                                {"function": {"name": name, "arguments": json.dumps(arguments, ensure_ascii=False)}}
                            ]
                        }
                    }
                ]
            }

    async def run():
        async with connect() as session:
            tools = await model_tools(session)

            async def execute(plan, prior):
                return await execute_plan(
                    plan,
                    question="调查经营情况",
                    scope=SCOPE,
                    seller_id="",
                    session=session,
                    local_tools=tools,
                    client=Worker(),
                    job="same-offline-job",
                    store=TaskStore(tmp_path / "tasks.sqlite"),
                    prior_artifacts=prior,
                )

            async def compose(result):
                assert all(node["handoff"]["source_ids"] for node in result["nodes"].values())
                return "经营调查完成"

            return await run_workflow({"nodes": [NODE]}, execute=execute, compose=compose, max_followup_rounds=1)

    result, answer = asyncio.run(run())
    assert len(result["artifacts"]) == 2 and len(result["workflow"]["round_task_ids"]) == 2
    assert set(jobs) == {"same-offline-job"} and answer


def test_validation_node_runs_after_composition():
    from investigation.workflow import run_workflow

    seen = []

    async def execute(plan, prior):
        return outcome(NODE)

    async def compose(result):
        seen.append("compose")
        return {"answer": "draft"}

    async def validate(result, delivery):
        seen.append("validate")
        delivery["answer"] = "validated"

    result, delivery = asyncio.run(
        run_workflow({"nodes": [NODE]}, execute=execute, compose=compose, validate=validate, max_followup_rounds=0)
    )
    assert seen == ["compose", "validate"] and delivery["answer"] == "validated"
    assert result["workflow"]["steps"][-1] == "validate"


def test_repeated_followup_is_not_executed_again():
    from investigation.workflow import run_workflow

    suggestion = {
        "agent": "operations",
        "objective": "核查经营构成",
        "capabilities": ["metrics"],
        "evidence": ["summary"],
        "reason": "对照现有发现",
        "source_ids": ["A1"],
    }
    calls = []

    async def execute(plan, prior):
        calls.append(1)
        return outcome(plan["nodes"][0], [suggestion])

    async def compose(result):
        return "结果"

    result, answer = asyncio.run(
        run_workflow({"nodes": [NODE]}, execute=execute, compose=compose, max_followup_rounds=3)
    )
    assert len(calls) == 2 and len(result["artifacts"]) == 2

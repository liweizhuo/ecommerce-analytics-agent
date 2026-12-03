"""Representative seller investigation uses the real workflow and local data."""

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
SCOPE = {"start": "2016-09-04", "end": "2018-10-17", "state": "全部", "category": "全部", "min_orders": 100}


def test_worker_task_explicitly_carries_selected_entities(tmp_path, monkeypatch):
    from agent_runtime.task_store import TaskStore
    from investigation import scheduler

    captured = []

    async def worker(task, **kwargs):
        captured.append(task)
        return {"status": "completed", "artifacts": {}, "gaps": []}

    monkeypatch.setattr(scheduler, "run_worker", worker)
    targets = [{"entity_type": "seller", "entity_id": "a" * 32, "seller_id": "a" * 32, "ref": "rank:1"}]
    plan = {
        "nodes": [
            {
                "id": "profile",
                "agent": "supply",
                "objective": "调查选中商家",
                "depends_on": [],
                "capabilities": ["metrics"],
                "evidence": ["seller_group_profile"],
            }
        ]
    }
    asyncio.run(
        scheduler.execute_plan(
            plan,
            question="分析这些商家",
            scope=SCOPE,
            seller_id="",
            session=None,
            local_tools=[],
            client=None,
            job="offline",
            store=TaskStore(tmp_path / "tasks.sqlite"),
            business={"selected_entities": targets, "sql_tables": {}, "definitions": {}},
        )
    )
    assert captured[0]["targets"] == targets


def test_complete_seller_journey_real_data_and_mcp(tmp_path):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from check_demo import journey

    report = journey(tmp_path / "journey")
    assert report["status"] == "passed_offline_integration", report["checks"]
    assert all(report["checks"].values()) and report["external_model_requests"] == 0
    assert report["semantic_quality_certified"] is False
    assert (tmp_path / "journey" / "demo.md").exists()


def test_optional_task_store_is_forwarded_to_legacy_business_runner(tmp_path, monkeypatch):
    from agent_runtime import chat_bridge
    from agent_runtime.task_store import TaskStore

    captured = {}

    async def runner(*args, **kwargs):
        captured.update(kwargs)
        return {"status": "completed"}

    monkeypatch.setattr(chat_bridge, "run_agent", runner)
    task_store = TaskStore(tmp_path / "isolated.sqlite")
    args = {
        "current_start": "2017-04-01",
        "current_end": "2017-06-30",
        "reference_start": "2017-01-01",
        "reference_end": "2017-03-31",
        "metric": "orders",
        "dimensions": ["state"],
    }
    asyncio.run(
        chat_bridge.execute(
            args,
            question="比较经营",
            scope=SCOPE,
            seller_id="",
            client=None,
            usage=None,
            job="offline",
            task_store=task_store,
        )
    )
    assert captured["store"] is task_store


def test_dependent_agent_receives_professional_findings_not_only_raw_tables(tmp_path, monkeypatch):
    from agent_runtime.task_store import TaskStore
    from investigation import scheduler

    captured = {}

    async def worker(task, **kwargs):
        name = task["node"]["id"]
        captured[name] = task
        if name == "overview":
            artifact = {
                "tool": "analyze_data",
                "arguments": {},
                "scope": SCOPE,
                "seller_id": "",
                "result": {"intent": "summary", "orders": 10},
            }
            return {
                "status": "completed",
                "artifacts": {"A1": artifact},
                "gaps": [],
                "handoff": {
                    "source_ids": ["overview/A1"],
                    "findings": [{"text": "买家覆盖是待核查的解释线索。", "source_ids": ["overview/A1"]}],
                    "hypotheses": [],
                },
            }
        return {"status": "completed", "artifacts": {}, "gaps": []}

    monkeypatch.setattr(scheduler, "run_worker", worker)
    nodes = [
        {
            "id": "overview",
            "agent": "supply",
            "objective": "取得画像",
            "depends_on": [],
            "capabilities": ["metrics"],
            "evidence": ["summary"],
        },
        {
            "id": "business",
            "agent": "operations",
            "objective": "综合发现",
            "depends_on": ["overview"],
            "capabilities": ["metrics"],
            "evidence": ["summary"],
        },
    ]
    asyncio.run(
        scheduler.execute_plan(
            {"nodes": nodes},
            question="分析原因",
            scope=SCOPE,
            seller_id="",
            session=None,
            local_tools=[],
            client=None,
            job="offline",
            store=TaskStore(tmp_path / "tasks.sqlite"),
            business={"definitions": {}, "sql_tables": {}},
        )
    )
    findings = captured["business"]["dependency_handoffs"]["overview"]["findings"]
    assert findings[0]["text"].startswith("买家覆盖") and findings[0]["source_ids"] == ["overview/A1"]


def test_unknown_sources_are_not_forwarded_as_professional_findings():
    from investigation.handoff import model_handoff

    handoff = {
        "source_ids": ["old/A1"],
        "findings": [{"text": "无当前来源的旧结论", "source_ids": ["old/A1"]}],
        "hypotheses": [],
    }
    mapped = model_handoff(handoff, {"current/A1": "current/A1"})
    assert mapped["source_ids"] == [] and mapped["findings"] == []
    assert handoff["findings"][0]["source_ids"] == ["old/A1"]

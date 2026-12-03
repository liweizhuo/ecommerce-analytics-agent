import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import pytest
from agent_runtime.definitions import AgentDefinition
from agent_runtime.runner import run_agent
from agent_runtime.task_store import TaskStore
from llm_runtime import ROOT, UsageStore

TASK = {
    "question": "拆解健康美容订单增长的地区与买家结构",
    "scope": {
        "start": "2016-09-04",
        "end": "2018-10-17",
        "state": "全部",
        "category": "health_beauty",
        "min_orders": 100,
    },
    "current_start": "2018-01-01",
    "current_end": "2018-10-17",
    "reference_start": "2017-01-01",
    "reference_end": "2017-12-31",
    "metric": "orders",
    "dimensions": ["state", "customer_type"],
}


class Model:
    def __init__(self, mode="normal"):
        self.calls = 0
        self.mode = mode

    def call(self, messages, *args, **kw):
        self.calls += 1
        c = json.loads(messages[1]["content"])
        art = c["artifacts"]
        if self.mode == "no_finish":
            return {"choices": [{"message": {"content": "完成了"}}]}
        if self.mode == "early" and self.calls == 1:
            name = "complete_task"
            params = {"artifact_ids": []}
        elif self.mode == "bad_scope" and self.calls == 1:
            name = "change_contributions"
            params = {"dimension": "state", "current_start": "2018-04-01"}
        elif len(art) < 2:
            name = "change_contributions"
            params = {"dimension": TASK["dimensions"][len(art)]}
        else:
            name = "complete_task"
            params = {"artifact_ids": list(art)}
        return {
            "choices": [{"message": {"tool_calls": [{"function": {"name": name, "arguments": json.dumps(params)}}]}}]
        }


def execute(tmp_path, mode):
    store = TaskStore(tmp_path / "tasks.sqlite")
    model = Model(mode)
    r = asyncio.run(
        run_agent(
            AgentDefinition.load(ROOT / "configs/agents/business-decomposition.md"),
            TASK,
            client=model,
            usage=UsageStore(tmp_path / "usage.sqlite"),
            store=store,
        )
    )
    assert store.load(r["task_id"]) == r
    return r, model


@pytest.mark.parametrize("mode", ["normal", "early", "bad_scope"])
def test_true_mcp_multistep_and_completion_feedback(tmp_path, mode):
    r, m = execute(tmp_path, mode)
    assert r["status"] == "completed", r
    assert len(r["artifacts"]) == 2 and r["completion"]["covered_dimensions"] == ["customer_type", "state"]
    assert all(a["result"]["reconciliation"]["delta"] == 1980 for a in r["artifacts"].values())
    assert m.calls == (3 if mode == "normal" else 4)
    if mode != "normal":
        assert any(e["event"] == "correction_required" for e in r["events"])


def test_text_without_completion_is_not_success(tmp_path):
    r, m = execute(tmp_path, "no_finish")
    from execution_limits import current_limits, execution_scope

    with execution_scope("investigation"):
        expected_steps = current_limits().worker_steps
    assert r["status"] == "partial" and not r["completion"] and m.calls == expected_steps


def test_definition_rejects_unknown_fields(tmp_path):
    p = tmp_path / "bad.md"
    p.write_text(
        '---\n{"name":"x","description":"x","tools":["x"],"max_steps":2,"oops":true}\n---\nhello', encoding="utf-8"
    )
    with pytest.raises(ValueError):
        AgentDefinition.load(p)

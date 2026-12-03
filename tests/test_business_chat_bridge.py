import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import agent_runtime.runner as runtime
from agent_runtime.task_store import TaskStore
from llm_runtime import Settings, UsageStore
from unified_agent import new_state, run

SCOPE = {"start": "2016-09-04", "end": "2018-10-17", "state": "全部", "category": "health_beauty", "min_orders": 100}


class ChatModel:
    def __init__(self):
        self.jobs = []
        self.contexts = []

    def call(self, messages, job, *args, **kwargs):
        self.jobs.append(job)
        c = json.loads(messages[1]["content"])
        self.contexts.append(c)
        if "artifacts" in c:
            artifacts = c["artifacts"]
            name = "change_contributions" if len(artifacts) < 2 else "complete_task"
            params = (
                {"dimension": ["state", "customer_type"][len(artifacts)]}
                if len(artifacts) < 2
                else {"artifact_ids": list(artifacts)}
            )
        elif not c["observations"]:
            name = "delegate_business_agent"
            params = {
                "current_start": "2018-01-01",
                "current_end": "2018-10-17",
                "reference_start": "2017-01-01",
                "reference_end": "2017-12-31",
                "metric": "orders",
                "dimensions": ["state", "customer_type"],
            }
        else:
            return {
                "choices": [
                    {
                        "message": {
                            "content": "本期订单5350单，对比期3370单，增加1980单。地区和买家结构贡献已分别对账。[T1][T2]"
                        }
                    }
                ]
            }
        return {
            "choices": [{"message": {"tool_calls": [{"function": {"name": name, "arguments": json.dumps(params)}}]}}]
        }


def test_chat_delegates_real_multistep_and_reuses_evidence(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime, "TaskStore", lambda path: TaskStore(tmp_path / "tasks.sqlite"))
    model = ChatModel()
    usage = UsageStore(tmp_path / "usage.sqlite")
    settings = Settings("fake", "https://dashscope.aliyuncs.com/compatible-mode/v1", "qwen-plus")
    r, state = asyncio.run(
        run(
            "健康美容18年比17年订单为什么增加，查地区和买家结构",
            new_state(SCOPE),
            settings=settings,
            store=usage,
            client=model,
        )
    )
    assert r["status"] == "complete", r
    assert len(model.jobs) == 5 and len(set(model.jobs)) == 1
    assert r["answer_source"] == "coordinator_business_analysis"
    assert "增加1980单" in r["answer"]  # Final analysis is generated after specialist data delivery.
    assert len(r["evidence"]) == 2
    trace = r["trace"][0]
    assert trace["agent"] == "经营与统计 Agent · 两期拆解" and trace["task_status"] == "completed"
    assert TaskStore(tmp_path / "tasks.sqlite").load(trace["task_id"])["status"] == "completed"
    assert [s["evidence_id"] for s in trace["substeps"]] == ["T1", "T2"]
    assert all(d["reconciliation"]["delta"] == 1980 for d in r["evidence"].values())
    assert state["last_observation"]["kind"] == "change_contributions"
    again, _ = asyncio.run(
        run(
            "健康美容18年比17年订单为什么增加，查地区和买家结构",
            new_state(SCOPE),
            settings=settings,
            store=usage,
            client=model,
        )
    )
    assert again["cache_hit"] and len(model.jobs) == 5


def test_partial_worker_remains_partial_and_preserves_all_sources(tmp_path, monkeypatch):
    import unified_agent

    async def partial(arguments, **kwargs):
        return {
            "task_id": "partial-task",
            "status": "partial",
            "completion": None,
            "artifacts": {},
            "message": "尚未取得全部维度证据。",
        }

    monkeypatch.setattr(unified_agent, "execute_business", partial)

    class PartialModel(ChatModel):
        def call(self, messages, job, *args, **kwargs):
            c = json.loads(messages[1]["content"])
            if "instruction" in c:
                assert not args[-1]
                return {"choices": [{"message": {"content": "调查尚未完成。"}}]}
            return super().call(messages, job, *args, **kwargs)

    r, _ = asyncio.run(
        run(
            "查健康美容两期经营贡献",
            new_state(SCOPE),
            settings=Settings("fake", "https://dashscope.aliyuncs.com/compatible-mode/v1", "qwen-plus"),
            store=UsageStore(tmp_path / "usage.sqlite"),
            client=PartialModel(),
        )
    )
    assert r["status"] == "partial" and r["trace"][0]["partial"]


def test_multidimension_fallback_preserves_each_reference():
    from unified_agent import grounded_fallback

    def data(dimension):
        return {
            "kind": "change_contributions",
            "available": True,
            "dimension": dimension,
            "metric": "orders",
            "reconciliation": {"current": 5350, "reference": 3370, "delta": 1980},
            "rows": [
                {
                    "group": "SP" if dimension == "state" else "首次观察买家",
                    "delta": 1179 if dimension == "state" else 1922,
                }
            ],
        }

    text = grounded_fallback({"T1": data("state"), "T2": data("customer_type")})
    assert "[T1]" in text and "[T2]" in text and "SP" in text and "首次观察买家" in text

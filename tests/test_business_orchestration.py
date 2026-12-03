import asyncio
import copy
import json
import sys
import threading
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
from agent_runtime.task_store import TaskStore
from investigation.contracts import validate_plan
from investigation.scheduler import execute_plan
from investigation.worker import check_completion, read_evidence
from mcp_bridge import connect, model_tools

SCOPE = {"start": "2016-09-04", "end": "2018-10-17", "state": "全部", "category": "baby", "min_orders": 100}


def node(ident, agent, capability, evidence, depends=()):
    return {
        "id": ident,
        "agent": agent,
        "objective": ident,
        "depends_on": list(depends),
        "capabilities": [capability],
        "evidence": [evidence],
    }


class Model:
    def __init__(self, start_barrier=None):
        self.start_barrier = start_barrier
        self.jobs = []
        self.calls = []
        self.lock = threading.Lock()
        self.active = 0
        self.max_active = 0

    def call(self, messages, job, *args, **kw):
        c = json.loads(messages[1]["content"])
        with self.lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
            self.jobs.append(job)
            self.calls.append(c)
        try:
            # A handshake proves overlap without assuming a 30 ms scheduler window.
            if self.start_barrier is not None and not c["observations"] and not c.get("dependency_evidence"):
                self.start_barrier.wait(timeout=10)
            else:
                time.sleep(0.03)
            obs = c["observations"]
            if c.get("unread_dependencies") and obs:
                name = "read_evidence"
                parameters = {
                    "reference": next(
                        ref for ref in c["dependency_evidence"] if ref.split("/")[0] in c["unread_dependencies"]
                    )
                }
            elif obs:
                name = "complete_task"
                parameters = {
                    "artifact_ids": list(obs),
                    "summary": "已取得并核实任务要求的数据。",
                    "open_questions": [],
                }
                comments = [(ref, data) for ref, data in obs.items() if "sample_count" in data]
                if comments and comments[0][1]["rows"]:
                    ref, data = comments[0]
                    row = data["rows"][0]
                    parameters["sample_findings"] = [
                        {
                            "artifact_id": ref,
                            "comment_ref": row["ref"],
                            "quote": row["text"][:50],
                            "translation": "样本中的具体体验待结合原文核查。",
                            "issue": "评论体验",
                        }
                    ]
            elif c["objective"] == "delivery":
                name = "analyze_data"
                parameters = {"kind": "delivery"}
            elif c["objective"] == "reviews":
                assert c["dependency_evidence"]
                name = "comments"
                parameters = {}
            elif c["objective"] == "customers":
                name = "analyze_data"
                parameters = {"kind": "repeat"}
            elif c["objective"] == "products":
                name = "readonly_sql"
                parameters = {"sql": "SELECT COUNT(DISTINCT product_id) AS products FROM items"}
            else:
                name = "analyze_data"
                parameters = {"kind": "summary"}
            return {
                "choices": [
                    {"message": {"tool_calls": [{"function": {"name": name, "arguments": json.dumps(parameters)}}]}}
                ]
            }
        finally:
            with self.lock:
                self.active -= 1


def execute(tmp_path, plan, model=None):
    model = model or Model()
    store = TaskStore(tmp_path / "tasks.sqlite")

    async def check():
        async with connect() as session:
            return await execute_plan(
                plan,
                question="调查母婴经营和履约，并核实评论样本",
                scope=SCOPE,
                seller_id="",
                session=session,
                local_tools=await model_tools(session),
                client=model,
                job="shared-job",
                store=store,
            )

    result = asyncio.run(check())
    assert store.load(result["task_id"]) == result
    return result, model


def test_parallel_dependency_actual_mcp_and_evidence(tmp_path):
    plan = {
        "nodes": [
            node("baseline", "operations", "metrics", "summary"),
            node("delivery", "fulfillment", "delivery", "delivery"),
            node("reviews", "reviews", "review_samples", "comments", ["delivery"]),
        ]
    }
    result, model = execute(tmp_path, plan, Model(threading.Barrier(2)))
    assert result["status"] == "completed", result
    assert set(result["artifacts"]) == {"baseline/A1", "delivery/A1", "reviews/A1"}
    assert all(x == "shared-job" for x in model.jobs) and model.max_active >= 2
    assert model.calls[-1]["scope"] == SCOPE
    steps = result["events"]
    assert steps.index({"node": "delivery", "event": "completed"}) < steps.index(
        {"node": "reviews", "event": "started"}
    )
    assert result["artifacts"]["baseline/A1"]["result"]["rows"][0]["orders"] == 2792


def test_missing_capability_preserves_independent_work_and_blocks_dependency(tmp_path):
    plan = {
        "nodes": [
            node("baseline", "operations", "metrics", "summary"),
            node("weather", "fulfillment", "historical_weather", "sql"),
            node("dependent", "reviews", "review_samples", "comments", ["weather"]),
        ]
    }
    result, model = execute(tmp_path, plan)
    assert result["status"] == "partial" and result["nodes"]["weather"]["status"] == "needs_data"
    assert result["nodes"]["dependent"]["status"] == "skipped_dependency" and len(model.calls) == 2
    assert result["artifacts"]["baseline/A1"]["result"]["rows"][0]["orders"] == 2792
    assert any(g.get("capability") == "historical_weather" for g in result["gaps"])


def test_outcome_condition_skips_only_when_known_false(tmp_path):
    baseline = node("baseline", "operations", "metrics", "summary")
    follow = node("delivery", "fulfillment", "delivery", "delivery", ["baseline"])
    follow["when"] = {
        "node": "baseline",
        "artifact_kind": "summary",
        "path": ["rows", 0, "orders"],
        "operator": "gt",
        "value": 999999,
    }
    result, model = execute(tmp_path, {"nodes": [baseline, follow]})
    assert (
        result["status"] == "completed"
        and result["nodes"]["delivery"]["status"] == "skipped_condition"
        and len(model.calls) == 2
    )
    follow["when"]["path"] = ["rows", 0, "unknown_metric"]
    result, model = execute(tmp_path, {"nodes": [baseline, follow]})
    assert result["status"] == "partial" and result["nodes"]["delivery"]["status"] == "needs_data"


def test_contract_rejects_cycles_unknown_capability_and_cross_role_tools():
    a = node("a", "operations", "metrics", "summary", ["b"])
    b = node("b", "operations", "metrics", "summary", ["a"])
    with pytest.raises(ValueError):
        validate_plan({"nodes": [a, b]})
    for role, cap in [("reviews", "sql"), ("operations", "fake_weather")]:
        with pytest.raises(ValueError):
            validate_plan({"nodes": [node("a", role, cap, "sql")]})


def test_read_evidence_pages_do_not_drop_original_rows():
    data = {"scope": SCOPE, "rows": [{"n": n} for n in range(31)]}
    upstream = {"a/A1": {"tool": "readonly_sql", "scope": SCOPE, "result": data}}
    page = read_evidence(upstream, {"reference": "a/A1", "section": "rows", "offset": 20, "limit": 10})
    assert (
        page["total_rows"] == 31
        and page["has_more"]
        and page["rows"][0]["n"] == 20
        and len(upstream["a/A1"]["result"]["rows"]) == 31
    )
    with pytest.raises(ValueError):
        read_evidence(upstream, {"reference": "unknown"})


def test_valid_alternative_evidence_preserves_facts_and_records_uncovered_plan():
    task = {"scope": SCOPE, "seller_id": "", "question": "履约原因", "node": {"evidence": ["delivery"]}}
    artifacts = {"A1": {"scope": SCOPE, "seller_id": "", "result": {"intent": "summary", "rows": [{"orders": 2792}]}}}
    completion = check_completion(task, artifacts, {"artifact_ids": ["A1"], "summary": "2792单", "open_questions": []})
    assert completion["uncovered_planned_evidence"] == ["delivery"]


def test_chat_uses_business_dag_and_maps_all_sources(tmp_path, monkeypatch):
    import investigation.scheduler as scheduler
    from llm_runtime import Settings, UsageStore
    from unified_agent import new_state, run

    monkeypatch.setattr(scheduler, "TaskStore", lambda path: TaskStore(tmp_path / "tasks.sqlite"))

    class Coordinator(Model):
        def call(self, messages, job, *args, **kwargs):
            context = json.loads(messages[1]["content"])
            if "task" in context:
                return super().call(messages, job, *args, **kwargs)
            plan = {
                "nodes": [
                    node("delivery", "fulfillment", "delivery", "delivery"),
                    node("reviews", "reviews", "review_samples", "comments", ["delivery"]),
                ]
            }
            return {
                "choices": [
                    {
                        "message": {
                            "tool_calls": [
                                {"function": {"name": "delegate_investigation", "arguments": json.dumps(plan)}}
                            ]
                        }
                    }
                ]
            }

    model = Coordinator()
    result, state = asyncio.run(
        run(
            "查看母婴配送表现和评论样本",
            new_state(SCOPE),
            client=model,
            settings=Settings("fake", "https://dashscope.aliyuncs.com/compatible-mode/v1", "qwen-plus"),
            store=UsageStore(tmp_path / "usage.sqlite"),
        )
    )
    assert result["status"] == "complete" and result["answer_source"] == "business_investigation", result
    assert len(result["evidence"]) == 2 and "[T1]" in result["answer"] and "[T2]" in result["answer"]
    assert (
        "delegate_investigation" not in result["mcp"]["discovered_tools"]
        and "delegate_investigation" in result["mcp"]["coordinator_tools"]
    )
    assert {s["agent"] for s in result["trace"][0]["substeps"]} == {"履约分析 Agent", "评论与体验 Agent"}
    assert all(item["transport"] == "mcp-stdio" for item in result["trace"][0]["substeps"])


def test_product_and_customer_agents_use_the_same_real_runtime(tmp_path):
    result, model = execute(
        tmp_path,
        {"nodes": [node("products", "supply", "sql", "sql"), node("customers", "customers", "repeat", "repeat")]},
        Model(threading.Barrier(2)),
    )
    assert result["status"] == "completed", result
    assert result["nodes"]["products"]["agent"] == "supply" and result["nodes"]["customers"]["agent"] == "customers"
    assert result["artifacts"]["products/A1"]["result"]["rows"][0]["products"] > 0
    assert result["artifacts"]["customers/A1"]["result"]["intent"] == "repeat"
    assert model.max_active >= 2


def test_worker_may_cite_read_dependency_but_not_unread_evidence():
    from investigation.bridge import render_investigation

    task = {"scope": SCOPE, "seller_id": "", "question": "核实评论与履约", "node": {"evidence": ["comments"]}}
    own = {
        "A1": {
            "scope": SCOPE,
            "seller_id": "",
            "tool": "comments",
            "result": {
                "scope": SCOPE,
                "sample_count": 1,
                "matched_orders": 1,
                "rows": [{"ref": "E1", "text": "样本", "score": 1}],
            },
        }
    }
    upstream = {
        "delivery/A1": {
            "scope": SCOPE,
            "seller_id": "",
            "tool": "analyze_data",
            "result": {"scope": SCOPE, "intent": "delivery", "rows": [{"days": 12.5}]},
        }
    }
    args = {
        "artifact_ids": ["A1", "delivery/A1"],
        "summary": "阶段耗时12.5天，评论样本1条。",
        "open_questions": [],
        "sample_findings": [
            {
                "artifact_id": "A1",
                "comment_ref": "E1",
                "quote": "样本",
                "translation": "样本内容。",
                "issue": "样本体验",
            }
        ],
    }
    with pytest.raises(ValueError):
        check_completion(task, own, args)
    completion = check_completion(task, own, args, upstream)
    outcome = {
        "plan": {"nodes": [{"id": "reviews", "agent": "reviews", "objective": "核对评论"}]},
        "nodes": {"reviews": {"status": "completed", "artifacts": own, "completion": completion}},
        "gaps": [],
    }
    text = render_investigation(outcome, {"delivery/A1": "T1", "reviews/A1": "T2"})
    assert "[T1]" in text and "[T2]" in text


def test_natural_task_identifiers_and_evidence_aliases_are_supported():
    plan = validate_plan({"nodes": [node("review_samples_1", "reviews", "review_samples", "review_samples")]})
    assert plan["nodes"][0]["id"] == "review_samples_1" and plan["nodes"][0]["evidence"] == ["comments"]


def test_comment_row_references_resolve_to_unique_real_artifact():
    task = {"scope": SCOPE, "seller_id": "", "question": "样本诉求", "node": {"evidence": ["comments"]}}
    own = {
        "A1": {
            "scope": SCOPE,
            "seller_id": "",
            "tool": "comments",
            "result": {
                "scope": SCOPE,
                "sample_count": 2,
                "matched_orders": 2,
                "rows": [{"ref": "E1", "text": "原文1"}, {"ref": "E2", "text": "原文2"}],
            },
        }
    }
    result = check_completion(
        task,
        own,
        {
            "artifact_ids": ["E1", "E2"],
            "summary": "已核查2条样本。",
            "open_questions": [],
            "sample_findings": [
                {"artifact_id": "A1", "comment_ref": "E1", "quote": "原文1", "translation": "原文1。", "issue": "体验"}
            ],
        },
    )
    assert result["artifact_ids"] == ["A1"]
    with pytest.raises(ValueError):
        check_completion(task, own, {"artifact_ids": ["E9"], "summary": "未知样本", "open_questions": []})


def test_comment_number_is_checked_against_quote_without_becoming_business_metric():
    task = {"scope": SCOPE, "seller_id": "", "question": "评论诉求", "node": {"evidence": ["comments"]}}
    own = {
        "A1": {
            "scope": SCOPE,
            "seller_id": "",
            "result": {"sample_count": 1, "matched_orders": 1, "rows": [{"ref": "E1", "text": "esperei 28 dias"}]},
        }
    }
    args = {
        "artifact_ids": ["A1"],
        "summary": "样本反映等待时间长。",
        "open_questions": [],
        "sample_findings": [
            {
                "artifact_id": "A1",
                "comment_ref": "E1",
                "quote": "esperei 28 dias",
                "translation": "等了28天。",
                "issue": "等待时间长",
            }
        ],
    }
    assert check_completion(task, own, args)["sample_findings"][0]["translation"] == "等了28天。"
    bad = copy.deepcopy(args)
    bad["sample_findings"][0]["quote"] = "没有出现的原文"
    with pytest.raises(ValueError):
        check_completion(task, own, bad)
    bad = copy.deepcopy(args)
    bad["sample_findings"][0]["translation"] = "等了999天。"
    with pytest.raises(ValueError):
        check_completion(task, own, bad)


def test_fact_fallback_preserves_missing_stage_values():
    from investigation.bridge import render_investigation

    data = {
        "intent": "delivery",
        "rows": [{"阶段": "下单→送达", "有效订单": 0, "中位数（天）": None, "P90（天）": None}],
    }
    outcome = {
        "plan": {"nodes": [{"id": "d", "agent": "fulfillment", "objective": "履约"}]},
        "nodes": {
            "d": {
                "status": "completed",
                "artifacts": {"A1": {"result": data}},
                "completion": {"summary": "不能把缺失当零", "artifact_ids": ["A1"], "open_questions": []},
            }
        },
        "gaps": [],
    }
    text = render_investigation(outcome, {"d/A1": "T1"})
    assert "未知" in text and "0.00" not in text and "[T1]" in text


def test_composition_cannot_invent_fields_or_hide_completed_evidence():
    from investigation.bridge import validate_composition

    outcome = {"plan": {"nodes": [{"id": "d"}]}, "nodes": {"d": {"status": "completed", "artifacts": {"A1": {}}}}}
    evidence = {"T1": {"intent": "delivery", "rows": []}}
    mapping = {"d/A1": "T1"}
    selection = {"evidence_refs": ["T1"], "review_topics": [], "next_capabilities": []}
    assert validate_composition(outcome, evidence, mapping, selection) == selection
    with pytest.raises(ValueError):
        validate_composition(outcome, evidence, mapping, dict(selection, causal_proof="已证明"))
    with pytest.raises(ValueError):
        validate_composition(outcome, evidence, mapping, dict(selection, evidence_refs=["T9"]))


def test_structured_composition_uses_source_values_not_model_arithmetic():
    from investigation.bridge import synthesize

    class Final:
        def call(self, *args, **kwargs):
            assert kwargs["auto_tools"] is True
            return {"choices": [{"message": {"content": "运输阶段中位数7.13天，P90为19.08天。[T1]"}}]}

    data = {"intent": "delivery", "rows": [{"阶段": "运输", "有效订单": 20, "中位数（天）": 7.13, "P90（天）": 19.08}]}
    outcome = {
        "plan": {"nodes": [{"id": "d", "agent": "fulfillment", "objective": "履约表现"}]},
        "nodes": {
            "d": {
                "status": "completed",
                "artifacts": {"A1": {"result": data}},
                "completion": {
                    "artifact_ids": ["A1"],
                    "summary": "无依据的占比71%，人工标注已证明",
                    "open_questions": [],
                },
            }
        },
        "gaps": [],
    }
    answer, _, _ = asyncio.run(synthesize(outcome, {"d/A1": "T1"}, {"T1": data}, "配送", SCOPE, Final(), "job"))
    assert "7.13" in answer and "19.08" in answer and "71%" not in answer and "人工标注" not in answer


def test_review_topic_duplicates_merge_but_unknown_comment_source_is_rejected():
    from investigation.bridge import validate_composition

    outcome = {"plan": {"nodes": []}, "nodes": {}}
    evidence = {
        "T1": {"intent": "delivery", "rows": []},
        "T2": {"sample_count": 1, "rows": [{"ref": "E1", "text": "质量和客服问题"}]},
    }
    selection = {
        "evidence_refs": ["T1", "T2"],
        "review_topics": [
            {"evidence_ref": "T2", "comment_ref": "E1", "categories": ["product_quality"]},
            {"evidence_ref": "T2", "comment_ref": "E1", "categories": ["service_contact"]},
        ],
        "next_capabilities": [],
    }
    normalized = validate_composition(outcome, evidence, {}, selection)
    assert len(normalized["review_topics"]) == 1 and normalized["review_topics"][0]["categories"] == [
        "product_quality",
        "service_contact",
    ]
    bad = copy.deepcopy(selection)
    bad["review_topics"][0]["evidence_ref"] = "T1"
    with pytest.raises(ValueError):
        validate_composition(outcome, evidence, {}, bad)


def test_only_missing_business_data_does_not_trigger_fake_synthesis(tmp_path, monkeypatch):
    import investigation.scheduler as scheduler
    from llm_runtime import Settings, UsageStore
    from unified_agent import new_state, run

    monkeypatch.setattr(scheduler, "TaskStore", lambda path: TaskStore(tmp_path / "tasks.sqlite"))

    class Planner:
        calls = 0

        def call(self, *args, **kwargs):
            self.calls += 1
            assert self.calls == 1, "缺少库存数据时不应再调用执行或综合模型"
            plan = {"nodes": [node("stock", "supply", "inventory", "sql")]}
            return {
                "choices": [
                    {
                        "message": {
                            "tool_calls": [
                                {"function": {"name": "delegate_investigation", "arguments": json.dumps(plan)}}
                            ]
                        }
                    }
                ]
            }

    model = Planner()
    result, _ = asyncio.run(
        run(
            "检查在售库存是否下降",
            new_state(SCOPE),
            client=model,
            settings=Settings("fake", "https://dashscope.aliyuncs.com/compatible-mode/v1", "qwen-plus"),
            store=UsageStore(tmp_path / "usage.sqlite"),
        )
    )
    assert model.calls == 1 and result["status"] == "partial" and not result["evidence"] and "库存" in result["answer"]


def test_graph_seller_ranking_preserves_context_for_followup(tmp_path, monkeypatch):
    import investigation.scheduler as scheduler
    from llm_runtime import Settings, UsageStore
    from unified_agent import new_state, prepare, run

    monkeypatch.setattr(scheduler, "TaskStore", lambda path: TaskStore(tmp_path / "tasks.sqlite"))

    class Ranking:
        def call(self, messages, *args, **kwargs):
            context = json.loads(messages[1]["content"])
            if "task" in context:
                if not context["observations"]:
                    name = "analyze_data"
                    payload = {"kind": "ranking", "group": "seller", "metric": "orders", "limit": 3}
                else:
                    name = "complete_task"
                    payload = {
                        "artifact_ids": list(context["observations"]),
                        "summary": "已核实商家订单排名。",
                        "open_questions": [],
                    }
            elif "evidence" in context:
                return {"choices": [{"message": {"content": "已核实商家订单量排行。[T1]"}}]}
            else:
                name = "delegate_investigation"
                payload = {"nodes": [node("ranking", "operations", "metrics", "ranking")]}
            return {
                "choices": [
                    {"message": {"tool_calls": [{"function": {"name": name, "arguments": json.dumps(payload)}}]}}
                ]
            }

    result, state = asyncio.run(
        run(
            "查询商家订单排名前三",
            new_state(SCOPE),
            client=Ranking(),
            settings=Settings("fake", "https://dashscope.aliyuncs.com/compatible-mode/v1", "qwen-plus"),
            store=UsageStore(tmp_path / "usage.sqlite"),
        )
    )
    assert result["status"] == "complete" and result["answer_contract"] == "grounded_narrative_v2", result
    assert len(state["entity_context"]["objects"]) == 3
    next_state, _ = prepare("第二个商家的配送怎么样", state)
    assert next_state["seller_id"] == state["entity_context"]["objects"][1]["seller_id"]

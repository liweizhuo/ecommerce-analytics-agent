"""Offline seller journey: scripted decisions, real MCP/data/graphs and isolated stores.

This is an integration demonstration, never a live-model quality certification.
No provider client or API key is loaded. Each model decision is explicitly labelled.
"""

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
from agent_runtime.task_store import TaskStore
from conversation_store import ConversationStore
from llm_runtime import Settings, UsageStore, read_policy
from studio_backend import StudioService
from unified_agent import VERSION, run

SCOPE = {"start": "2016-09-04", "end": "2018-10-17", "state": "全部", "category": "全部", "min_orders": 100}
QUESTIONS = ["哪些商家的订单最多？", "分析一下这些商家为什么订单多。", "第二个商家呢？"]


def tool(name, arguments):
    return {
        "choices": [
            {
                "message": {
                    "tool_calls": [{"function": {"name": name, "arguments": json.dumps(arguments, ensure_ascii=False)}}]
                }
            }
        ]
    }


def text(value):
    return {"choices": [{"message": {"content": value}}]}


def plan():
    return {
        "nodes": [
            {
                "id": "overview",
                "agent": "supply",
                "objective": "取得选中商家经营画像与描述性基准",
                "depends_on": [],
                "capabilities": ["seller_group_profile"],
                "evidence": ["seller_group_profile"],
            },
            {
                "id": "goods",
                "agent": "supply",
                "objective": "比较选中商家的成交商品结构",
                "depends_on": ["overview"],
                "capabilities": ["sql"],
                "evidence": ["sql"],
            },
            {
                "id": "customers",
                "agent": "customers",
                "objective": "复用画像分析观察买家和复购",
                "depends_on": ["overview"],
                "capabilities": ["metrics"],
                "evidence": ["seller_group_profile"],
            },
            {
                "id": "business",
                "agent": "operations",
                "objective": "综合商品与顾客发现，判断规模解释与待验证假设",
                "depends_on": ["goods", "customers"],
                "capabilities": ["metrics"],
                "evidence": ["seller_group_profile", "sql"],
            },
        ]
    }


class ScriptedModel:
    """Planning, reasoning and prose are scripted; tool values and execution are real."""

    def __init__(self):
        self.events = []

    def call(self, messages, job, phase, tools=None, **kwargs):
        context = json.loads(messages[1]["content"])
        names = {item["function"]["name"] for item in tools or []}
        actor = context.get("objective") or ("coordinator-synthesis" if "evidence" in context else "coordinator")
        self.events.append(
            {
                "actor": actor,
                "job": job,
                "phase": phase,
                "available_tools": sorted(names),
                "targets": context.get("targets", []),
                "dependency_handoffs": context.get("dependency_handoffs", {}),
                "read_dependencies": [item["reference"] for item in context.get("evidence_views", [])],
                "known_sources": list(context.get("evidence", context.get("observations", {}))),
                "handoffs": context.get("tasks", []),
            }
        )
        if "plan_analysis" in names and len(names) == 1:
            return tool(
                "plan_analysis",
                {
                    "kind": "performance",
                    "target_ref": "all",
                    "reason": "分析上一轮真实排名的整组商家。",
                    "execution": "investigation",
                    "investigation": plan(),
                },
            )
        if "evidence" in context:
            return text(self.synthesis(context))
        if "objective" in context:
            return self.worker(context)
        question = context["question"]
        observations = context.get("observations", {})
        if question == QUESTIONS[0]:
            if not observations:
                return tool("analyze_data", {"kind": "ranking", "group": "seller", "metric": "orders", "limit": 3})
            ref, data = next(iter(observations.items()))
            return text(
                "当前范围按单商家订单统计，订单最多的商家如下：\n\n|商家|订单数|\n|---|---:|\n"
                + "\n".join("|" + row["group"] + "|" + str(row["orders"]) + "|" for row in data["rows"])
                + "\n["
                + ref
                + "]"
            )
        if not observations:
            return tool("delegate_investigation", plan())
        raise AssertionError("Unexpected coordinator state; offline replay does not guess another path.")

    def worker(self, c):
        objective = c["objective"]
        observations = c["observations"]
        views = {view["reference"]: view for view in c["evidence_views"]}
        ids = [item.get("seller_id") or item["entity_id"] for item in c["targets"]]
        if not ids:
            raise AssertionError("Missing explicit investigation targets.")
        if objective.startswith("取得"):
            if not observations:
                return tool("seller_group_profile", {"seller_ids": ids})
            return tool(
                "complete_task",
                {
                    "artifact_ids": list(observations),
                    "summary": "已取得目标商家的规模、买家、成交商品覆盖和描述性对照。",
                    "open_questions": [],
                },
            )
        required = ["overview/A1", "goods/A1"] if objective.startswith("综合") else ["overview/A1"]
        unread = [ref for ref in required if ref not in views]
        if unread:
            return tool("read_evidence", {"reference": unread[0]})
        if objective.startswith("比较"):
            if not observations:
                # IDs come from the actual prior ranking, not a scenario fixture.
                quoted = ",".join("'" + sid + "'" for sid in ids)
                sql = (
                    "SELECT i.seller_id,i.category,COUNT(DISTINCT o.order_id) AS orders,COUNT(DISTINCT i.product_id) AS products FROM orders o JOIN items i ON o.order_id=i.order_id WHERE o.seller_count=1 AND i.seller_id IN ("
                    + quoted
                    + ") GROUP BY i.seller_id,i.category ORDER BY i.seller_id,orders DESC"
                )
                return tool("readonly_sql", {"sql": sql})
            return tool(
                "complete_task",
                {
                    "artifact_ids": list(observations) + required,
                    "summary": "商家"
                    + next(iter(observations.values()))["rows"][0]["seller_id"]
                    + "的"
                    + next(iter(observations.values()))["rows"][0]["category"]
                    + "品类涉及"
                    + str(next(iter(observations.values()))["rows"][0]["orders"])
                    + "单；这是成交结构线索，不能把跨品类订单直接相加。",
                    "open_questions": [],
                    "hypotheses": ["成交商品覆盖差异可能解释规模差异。"],
                },
            )
        if objective.startswith("复用"):
            return tool(
                "complete_task",
                {
                    "artifact_ids": required,
                    "summary": "画像已有观察买家与复购数据，直接复用，低复购不等于生命周期新客持续流入。",
                    "open_questions": [],
                    "hypotheses": ["买家覆盖可能比购买频次更能解释订单规模差异。"],
                },
            )
        if set(c.get("dependency_handoffs", {})) != {"goods", "customers"}:
            raise AssertionError("Business agent did not receive both professional deliveries.")
        return tool(
            "complete_task",
            {
                "artifact_ids": required,
                "summary": "商品与顾客发现应联合解释；成交月份是观察覆盖，不能作为开店时长。",
                "open_questions": ["流量和获客原因尚无直接数据。"],
                "hypotheses": ["商品覆盖与观察买家覆盖是值得后续验证的规模线索。"],
            },
        )

    @staticmethod
    def synthesis(c):
        refs = c["evidence"]
        ref, profile = next((ref, data) for ref, data in refs.items() if data.get("kind") == "seller_group_profile")
        selected = profile["selected_medians"]
        peers = profile["comparison"]["medians"]
        first = profile["rows"][0]
        goods = next((ref for ref, data in refs.items() if data.get("kind") == "sql" or "sql" in data), None)
        subject = "这个商家" if len(profile["rows"]) == 1 else "这组商家"
        goods_data = refs.get(goods, {}) if goods else {}
        leaders = []
        for seller in profile["rows"]:
            candidates = [row for row in goods_data.get("rows", []) if row["seller_id"] == seller["seller_id"]]
            if candidates:
                leader = max(candidates, key=lambda row: row["orders"])
                leaders.append(
                    "商家"
                    + leader["seller_id"]
                    + "的主要成交品类为"
                    + leader["category"]
                    + "，涉及"
                    + str(leader["orders"])
                    + "单。["
                    + goods
                    + "]"
                )
        answer = (
            subject
            + "的订单规模，可以从观察买家覆盖与成交商品覆盖理解。\n\n"
            + "- 观察买家覆盖中位数为"
            + str(selected["buyers"])
            + "人，对照商家为"
            + str(peers["buyers"])
            + "人。"
            + "每位买家订单数分别为"
            + str(selected["orders_per_buyer"])
            + "与"
            + str(peers["orders_per_buyer"])
            + "。["
            + ref
            + "]\n"
            + "- 成交商品数中位数为"
            + str(selected["products"])
            + "，对照为"
            + str(peers["products"])
            + "；商品覆盖可能是规模差异的解释线索。["
            + ref
            + "]\n"
            + "- 有成交记录的月份中位数为"
            + str(selected["observed_months"])
            + "，这是观察覆盖，不是开店时长。["
            + ref
            + "]\n\n"
            + "例如商家"
            + first["seller_id"]
            + "在当前范围有"
            + str(first["orders"])
            + "单。["
            + ref
            + "]\n\n"
            + "\n".join(leaders)
            + "\n\n商品Agent核对了成交结构，顾客Agent复用了买家与复购数据，经营Agent综合了两方发现。"
            + ("[" + goods + "]" if goods else "")
            + "\n\n"
            + "这些对照是描述性的，尚未匹配品类与价格；获客、促销或选品优势可以作为后续验证的假设。"
        )
        return answer


def journey(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "result.json").exists():
        raise ValueError("Refusing to overwrite an existing demonstration record.")
    model = ScriptedModel()
    tasks = TaskStore(folder / "tasks.sqlite")
    usage = UsageStore(folder / "usage.sqlite")
    settings = Settings("offline", "https://offline.invalid", "scripted-offline")
    policy = read_policy()

    async def agent(question, state):
        return await run(question, state, settings=settings, policy=policy, client=model, store=usage, task_store=tasks)

    service = StudioService(
        store=ConversationStore(folder / "conversations.sqlite"), agent=agent, usage_reader=usage.snapshot
    )
    previous_log = os.environ.get("OLIST_MCP_LOG_DIR")
    os.environ["OLIST_MCP_LOG_DIR"] = str(folder / "mcp_logs")
    report = {
        "runtime_version": VERSION,
        "mode": "scripted-model-real-mcp",
        "external_model_requests": 0,
        "semantic_quality_certified": False,
        "turns": [],
        "status": "running",
    }
    thread = None
    try:
        for question in QUESTIONS:
            result = service.ask(dict(question=question, scope=SCOPE, **({"thread_id": thread} if thread else {})))
            thread = result["thread_id"]
            response = result["response"]
            delegated = [tasks.load(t["task_id"]) for t in response["trace"] if t.get("task_id")]
            report["turns"].append(
                {
                    "question": question,
                    "thread_id": thread,
                    "response": response,
                    "state": result["state"],
                    "investigations": delegated,
                }
            )
            if response["status"] != "complete":
                report["status"] = "incomplete"
                break
        else:
            report["status"] = "completed_offline"
    finally:
        if previous_log is None:
            os.environ.pop("OLIST_MCP_LOG_DIR", None)
        else:
            os.environ["OLIST_MCP_LOG_DIR"] = previous_log
        report.update(model_decisions=model.events, usage=usage.snapshot())
        (folder / "result.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    report["checks"] = check_journey(report)
    report["status"] = "passed_offline_integration" if all(report["checks"].values()) else "failed_offline_integration"
    (folder / "result.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_demo(folder, report)
    return report


def check_journey(report):
    import re

    from answer_validation import verify_answer
    from data_tools import query_sql
    from execution_limits import execution_scope

    turns = report["turns"]
    if len(turns) != 3:
        return {"all_three_turns": False}
    with execution_scope("investigation"):
        expected = query_sql(
            SCOPE,
            "SELECT single_seller_id AS seller_id, COUNT(*) AS orders FROM orders WHERE seller_count=1 GROUP BY single_seller_id ORDER BY orders DESC,seller_id LIMIT 3",
        )["rows"]
    expected_ids = [row["seller_id"] for row in expected]
    ranking = next(iter(turns[0]["response"]["evidence"].values()))["rows"]
    investigations = [turn["investigations"][0] for turn in turns[1:] if turn["investigations"]]
    checks = {
        "all_three_turns": all(turn["response"]["status"] == "complete" for turn in turns),
        "ranking_matches_independent_query": [(row["group"], row["orders"]) for row in ranking]
        == [(row["seller_id"], row["orders"]) for row in expected],
        "same_conversation": len({turn["thread_id"] for turn in turns}) == 1,
        "group_and_second_seller_tasks": len(investigations) == 2,
        "second_seller_bound": turns[2]["response"]["seller_id"] == expected_ids[1],
        "no_paid_usage": report["usage"]["requests"] == 0 and report["usage"]["confirmed_tokens"] == 0,
    }
    for index, investigation in enumerate(investigations):
        ids = expected_ids if index == 0 else [expected_ids[1]]
        nodes = investigation["nodes"]
        checks[f"targets_correct_{index}"] = all(
            [item["seller_id"] for item in node["task"]["targets"]] == ids for node in nodes.values()
        )
        checks[f"specialists_completed_{index}"] = set(nodes) == {"overview", "goods", "customers", "business"} and all(
            node["status"] == "completed" for node in nodes.values()
        )
        checks[f"dependencies_reused_{index}"] = all(
            not nodes[key]["artifacts"] and nodes[key]["handoff"]["source_ids"] for key in ["customers", "business"]
        )
        checks[f"business_receives_both_sources_{index}"] = set(nodes["business"]["handoff"]["source_ids"]) == {
            "overview/A1",
            "goods/A1",
        }
        keys = [
            json.dumps([a["tool"], a["arguments"], a["scope"]], sort_keys=True)
            for a in investigation["artifacts"].values()
        ]
        checks[f"no_duplicate_queries_{index}"] = len(keys) == len(set(keys)) == 2
        profile = nodes["overview"]["artifacts"]["A1"]["result"]
        counts = {row["seller_id"]: row["orders"] for row in profile["rows"]}
        goods = nodes["goods"]["artifacts"]["A1"]["result"]
        checks[f"category_count_within_same_population_{index}"] = all(
            row["orders"] <= counts[row["seller_id"]] for row in goods["rows"]
        )
    for index, turn in enumerate(turns):
        response = turn["response"]
        refs = set(re.findall(r"\[(T\d+)\]", response["answer"]))
        checks[f"references_current_{index}"] = (
            bool(refs) and refs <= set(response["evidence"]) and "T0" not in response["evidence"]
        )
        try:
            verify_answer(response["answer"], response["evidence"], turn["question"])
            checks[f"answer_data_checked_{index}"] = True
        except ValueError:
            checks[f"answer_data_checked_{index}"] = False
    planned = turns[1]["response"].get("analysis_plan", {})
    checks["planner_graph_dispatched_directly"] = (
        planned.get("execution") == "investigation"
        and turns[1]["response"]["trace"][1]["tool"] == "delegate_investigation"
        and turns[1]["response"]["trace"][1]["arguments"] == planned.get("investigation")
    )
    synthesis = [event for event in report["model_decisions"] if event["actor"] == "coordinator-synthesis"]
    business_calls = [event for event in report["model_decisions"] if event["actor"].startswith("综合商品")]
    checks["business_received_professional_findings"] = bool(business_calls) and all(
        set(event["dependency_handoffs"]) == {"goods", "customers"}
        and all(handoff["findings"] for handoff in event["dependency_handoffs"].values())
        for event in business_calls
    )
    checks["synthesis_received_professional_handoffs"] = len(synthesis) == 2 and all(
        len(event["handoffs"]) == 4 and all(task["handoff"]["findings"] for task in event["handoffs"])
        for event in synthesis
    )
    return checks


def write_demo(folder, report):
    lines = [
        "# 商家经营诊断：完整离线演示",
        "",
        "模型规划、推理和回答均为脚本替身；会话、LangGraph、MCP、数据查询、交接与校验为真实执行。此记录不认证真实模型质量。",
        "",
        "## 执行逻辑",
        "",
        "```mermaid",
        "flowchart TD",
        "    R[商家排名] --> P[协调器锁定对象]",
        "    P --> O[商品Agent取得经营画像]",
        "    O --> G[商品Agent补查成交结构]",
        "    O --> C[顾客Agent复用画像]",
        "    G --> B[经营Agent综合发现]",
        "    C --> B",
        "    B --> S[协调器回答并核对来源]",
        "    S --> F[追问第二个商家并重新取证]",
        "```",
        "",
    ]
    for index, turn in enumerate(report["turns"], 1):
        lines += ["## 对话" + str(index) + "：" + turn["question"], "", turn["response"]["answer"], ""]
        for investigation in turn["investigations"]:
            lines += ["### 专业任务与交接", "", "|节点|职责|实际新查询|交回来源|", "|---|---|---|---|"]
            for name, node in investigation["nodes"].items():
                queries = ", ".join(item["tool"] for item in node["artifacts"].values()) or "复用依赖，没有重复查询"
                lines.append(
                    "|"
                    + name
                    + "|"
                    + node["task"]["node"]["objective"]
                    + "|"
                    + queries
                    + "|"
                    + ", ".join(node["handoff"]["source_ids"])
                    + "|"
                )
            lines += ["", "### 各Agent实际交回的发现", ""]
            for name, node in investigation["nodes"].items():
                lines.append("- **" + name + "**：" + node["completion"]["summary"])
            lines.append("")
    lines += ["## 验证结果", "", "|检查|结果|", "|---|---|"]
    lines += ["|" + key + "|" + ("通过" if value else "失败") + "|" for key, value in report["checks"].items()]
    lines += ["", "外部模型请求：0；付费Token：0。完整证据、任务与模型替身调用记录见同目录[result.json](result.json)。"]
    (folder / "demo.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / ".cache/demo")
    args = parser.parse_args()
    result = journey(args.output)
    print(
        json.dumps(
            {
                "status": result["status"],
                "turns": len(result["turns"]),
                "external_model_requests": 0,
                "report": str(args.output / "result.json"),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()

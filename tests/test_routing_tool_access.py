import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import pytest
from llm_runtime import Settings, UsageStore
from unified_agent import new_state, run

SCOPE = {"start": "2016-09-04", "end": "2018-10-17", "state": "全部", "category": "全部", "min_orders": 100}


class QueryModel:
    def __init__(self, monthly=False):
        self.calls = []
        self.monthly = monthly

    def call(self, messages, job, phase, tools=None, **kwargs):
        context = json.loads(messages[1]["content"])
        self.calls.append(context)
        if context["observations"]:
            data = next(iter(context["observations"].values()))
            rows = data["rows"]
            if not self.monthly:
                assert len(rows) == 5
            content = (
                "；".join(str(row.get("group", row.get("month"))) + "：" + str(row["orders"]) + "单" for row in rows)
                + "。[T1]"
            )
            return {"choices": [{"message": {"content": content}}]}
        names = {t["function"]["name"] for t in tools}
        assert {"analyze_data", "readonly_sql", "compare_periods", "comments"} <= names
        assert "purchased_at" in context["business"]["sql_tables"]["orders"]
        if self.monthly:
            name = "readonly_sql"
            args = {
                "sql": "SELECT STRFTIME(purchased_at, '%Y-%m') AS month, COUNT(*) AS orders FROM orders GROUP BY month ORDER BY orders DESC, month LIMIT 3"
            }
        else:
            name = "analyze_data"
            args = {"kind": "ranking", "group": "seller", "metric": "orders", "limit": 5}
        return {"choices": [{"message": {"tool_calls": [{"function": {"name": name, "arguments": json.dumps(args)}}]}}]}


@pytest.mark.parametrize("question,monthly", [("哪些商家的订单最多？", False), ("订单规模最大的前三个月", True)])
def test_model_can_choose_actual_query_tools(tmp_path, question, monthly):
    model = QueryModel(monthly)
    result, _ = asyncio.run(
        run(
            question,
            new_state(SCOPE),
            settings=Settings("fake", "https://dashscope.aliyuncs.com/compatible-mode/v1", "configured-model"),
            client=model,
            store=UsageStore(tmp_path / "usage.sqlite"),
        )
    )
    assert result["status"] == "complete", {"answer": result.get("answer"), "trace": result.get("trace")}
    assert result["trace"][0]["tool"] == ("readonly_sql" if monthly else "analyze_data")
    assert not any(t["tool"] == "delegate_business_agent" for t in result["trace"])
    assert len(result["evidence"]["T1"]["rows"]) == (3 if monthly else 5)
    assert result["evidence"]["T1"]["rows"][0]["orders"] == (7544 if monthly else 1823)


def test_identical_periods_do_not_launch_change_agent():
    from agent_runtime.chat_bridge import execute

    args = {
        "current_start": "2017-01-01",
        "current_end": "2017-03-31",
        "reference_start": "2017-01-01",
        "reference_end": "2017-03-31",
        "metric": "orders",
        "dimensions": ["seller"],
    }
    with pytest.raises(ValueError, match="完全相同"):
        asyncio.run(
            execute(args, question="订单最多的商家", scope=SCOPE, seller_id="", client=None, usage=None, job="test")
        )

import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import pytest
from data_tools import query_sql, validated_sql
from llm_runtime import GuardedClient, Settings, UsageStore, read_policy
from mcp_bridge import call, connect, model_tools
from unified_agent import new_state, run, verify_answer

SCOPE = {"start": "2016-09-04", "end": "2018-10-17", "state": "全部", "category": "baby", "min_orders": 100}


@pytest.mark.parametrize(
    "sql",
    [
        "DROP TABLE orders",
        "SELECT 1; SELECT 2",
        "SELECT * FROM read_csv('file.csv')",
        "SELECT * FROM raw_orders",
        "COPY orders TO 'x.csv'",
        "SELECT * FROM orders INTO other",
        "SELECT * FROM range(100000000)",
        "WITH RECURSIVE x AS (SELECT 1 UNION ALL SELECT 1 FROM x) SELECT * FROM x",
        "SELECT current_setting('home_directory')",
        "SELECT * FROM other.orders",
    ],
)
def test_sql_boundary(sql):
    with pytest.raises(ValueError):
        validated_sql(sql)


def test_sql_scoped_and_limited():
    r = query_sql(SCOPE, "SELECT count(*) AS n FROM orders")
    assert r["rows"] == [{"n": 2792}]
    r = query_sql(SCOPE, "SELECT order_id FROM orders")
    assert len(r["rows"]) == 100 and r["truncated"]
    r = query_sql(SCOPE, "WITH x AS (SELECT order_id FROM orders) SELECT count(*) AS n FROM x")
    assert r["rows"][0]["n"] == 2792


def test_real_mcp_transport():
    async def check():
        async with connect() as session:
            tools = await model_tools(session)
            assert {"seller_profile", "seller_peers"} <= {t["function"]["name"] for t in tools} and all(
                "scope" not in t["function"]["parameters"]["properties"] for t in tools
            )
            r = await call(session, "analyze_data", {"kind": "summary"}, SCOPE)
            assert r["rows"][0]["orders"] == 2792
            q = await call(session, "readonly_sql", {"sql": "SELECT count(*) AS n FROM orders"}, SCOPE)
            assert q["rows"][0]["n"] == 2792
            with pytest.raises(ValueError):
                await call(session, "readonly_sql", {"sql": "SELECT * FROM read_csv('x')"}, SCOPE)

    asyncio.run(check())


class Response:
    status_code = 200

    def __init__(self, msg):
        self.msg = msg

    def json(self):
        return {
            "choices": [{"message": self.msg, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 80, "completion_tokens": 20, "total_tokens": 100},
        }


class API:
    def __init__(self, mode="metric"):
        self.calls = []
        self.mode = mode

    def __call__(self, url, **kw):
        p = kw["json"]
        self.calls.append(p)
        assert p["tool_choice"] == "auto"
        c = json.loads(p["messages"][1]["content"])
        observations = c["observations"]
        if not observations:
            if self.mode == "sql":
                name = "readonly_sql"
                args = {"sql": "SELECT count(DISTINCT product_id) AS product_count FROM items"}
            elif self.mode == "ranking":
                name = "analyze_data"
                args = {"kind": "ranking", "group": "seller", "metric": "low_orders", "limit": 5}
            elif self.mode == "second":
                if not c["focus_seller"]:
                    name = "change_context"
                    args = {"seller_id": c["prior_observation"]["data"]["rows"][1]["group"]}
                else:
                    name = "analyze_data"
                    args = {"kind": "delivery"}
            else:
                name = "analyze_data"
                args = {"kind": "summary"}
            return Response(
                {
                    "tool_calls": [
                        {"id": "call", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}
                    ]
                }
            )
        first = next(iter(observations.values()))
        row = first["rows"][0]
        if self.mode == "metric":
            text = f"低评分比例为{row['low_rate']:.2%}，有效评价{row['rated_orders']}单。[T1]"
        elif self.mode == "bad_number":
            text = "订单有99999999999单。[T1]"
        else:
            text = "已完成查询，结果见数据依据。[T1]"
        return Response({"content": text})


def kwargs(tmp_path, api):
    store = UsageStore(tmp_path / "usage.sqlite")
    settings = Settings("fake", "https://dashscope.aliyuncs.com/compatible-mode/v1", "qwen-plus")
    policy = dict(read_policy(), daily_token_budget=1000000)
    # This fixture tests routing, not the real day grant (which changes by date).
    return {
        "store": store,
        "settings": settings,
        "policy": policy,
        "client": GuardedClient(settings, policy, store, api),
    }


def test_entity_only_clarifies_without_api(tmp_path):
    api = API()
    kw = kwargs(tmp_path, api)
    state = new_state(dict(SCOPE, category="全部"))
    r, state = asyncio.run(run("母婴", state, **kw))
    assert r["status"] == "clarify" and state["scope"]["category"] == "baby" and not api.calls


def test_model_tool_choice_crosses_mcp_and_cache(tmp_path):
    api = API()
    kw = kwargs(tmp_path, api)
    state = new_state(SCOPE)
    r, after = asyncio.run(run("母婴差评比例是多少", state, **kw))
    assert r["status"] == "complete" and len(api.calls) == 2
    assert r["trace"][0]["transport"] == "mcp-stdio" and r["trace"][0]["tool"] == "analyze_data"
    assert r["evidence"]["T1"]["rows"][0]["orders"] == 2792 and "[T1]" in r["answer"]
    serialized = json.loads(json.dumps(after, ensure_ascii=False))
    again, _ = asyncio.run(run("母婴差评比例是多少", serialized, **kw))
    assert again["cache_hit"] and len(api.calls) == 2


def test_model_can_use_readonly_sql(tmp_path):
    api = API("sql")
    r, _ = asyncio.run(run("母婴有多少不同商品", new_state(SCOPE), **kwargs(tmp_path, api)))
    assert (
        r["status"] == "complete"
        and r["trace"][0]["tool"] == "readonly_sql"
        and r["evidence"]["T1"]["rows"][0]["product_count"] > 0
    )


def test_second_seller_uses_observed_id(tmp_path):
    api = API("ranking")
    kw = kwargs(tmp_path, api)
    r, state = asyncio.run(run("母婴商家差评排名", new_state(SCOPE), **kw))
    sid = r["evidence"]["T1"]["rows"][1]["group"]
    api.mode = "second"
    next_result, state = asyncio.run(run("看看第二个商家的配送", state, **kw))
    assert next_result["status"] == "complete" and state["seller_id"] == sid
    assert next_result["trace"][0]["tool"] == "change_context" and next_result["trace"][1]["tool"] == "analyze_data"
    assert next_result["evidence"]["T1"]["seller_id"] == sid


def test_unbacked_answer_keeps_data(tmp_path):
    api = API("bad_number")
    r, _ = asyncio.run(run("查询订单", new_state(SCOPE), **kwargs(tmp_path, api)))
    assert "99999999999" not in r["answer"] and "answer_validation" in r and r["evidence"]


def test_unknown_citation_rejected():
    with pytest.raises(ValueError):
        verify_answer("有2单。[T9]", {"T1": {"rows": [{"n": 2}]}})


def test_identifier_digits_are_not_misread_as_metrics():
    sid = "5dceca129747e92ff8ef7a997dc4f8ca"
    e = {"T1": {"rows": [{"group": sid, "low_orders": 42}]}}
    assert verify_answer("商家" + sid + "有42单低评分。[T1]", e)
    with pytest.raises(ValueError):
        verify_answer("商家aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa有42单。[T1]", e)


def test_context_binding_keeps_previous_ordinal():
    from unified_agent import prepare

    a = "5dceca129747e92ff8ef7a997dc4f8ca"
    b = "855668e0971d4dfd7bef1b6a4133b41b"
    state = new_state(SCOPE)
    state["last_observation"] = {"scope": SCOPE, "rows": [{"group": a}, {"group": b}]}
    result, _ = prepare("看看第二个商家的配送", state)
    assert result["seller_id"] == b and result["reference_binding"]["requested_kind"] == "delivery"


def test_stage_share_invention_is_repaired_from_data():
    from unified_agent import grounded_fallback

    e = {
        "T1": {
            "intent": "delivery",
            "rows": [{"阶段": "下单 → 送达", "中位数（天）": 14.240208, "P90（天）": 29.9451, "有效订单": 267}],
        }
    }
    with pytest.raises(ValueError):
        verify_answer("运输阶段占全程50%。[T1]", e)
    assert "14.24天" in grounded_fallback(e) and "50%" not in grounded_fallback(e)


def test_summary_does_not_claim_seller_threshold_filter():
    evidence = {"T1": {"intent": "summary", "scope": {"min_orders": 100}, "rows": [{"orders": 2792}]}}
    with pytest.raises(ValueError):
        verify_answer("满足最小订单数100的商家集合中有2792单。[T1]", evidence)
    assert verify_answer("当前范围有2792单。[T1]", evidence)


def test_explicit_seller_order_ranking_never_needs_model(tmp_path):
    api = API()
    r, state = asyncio.run(
        run("哪个商家的订单数最多", new_state(dict(SCOPE, category="全部")), **kwargs(tmp_path, api))
    )
    assert not api.calls and r["answer_source"] == "verified_direct_ranking"
    assert r["trace"][0]["tool"] == "analyze_data" and r["trace"][0]["arguments"]["group"] == "seller"
    assert r["evidence"]["T1"]["rows"] and "请明确" not in r["answer"]
    assert str(r["evidence"]["T1"]["rows"][0]["orders"]) in r["answer"].replace(",", "")

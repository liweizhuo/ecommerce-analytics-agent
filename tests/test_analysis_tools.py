import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import pytest
from analysis_tools import ToolError, execute_tool
from analytics import load_data
from llm_runtime import (
    BudgetError,
    GuardedClient,
    ModelError,
    Settings,
    UsageStore,
    json_text,
    read_policy,
    read_settings,
    requests,
)


@pytest.fixture(scope="module")
def data():
    return load_data()


@pytest.fixture
def policy():
    p = read_policy()
    p["model_explanation_enabled"] = True
    return p


@pytest.fixture
def store(tmp_path):
    return UsageStore(tmp_path / "usage.sqlite")


@pytest.fixture
def scope(data):
    o, _, _ = data
    return {
        "start": str(o.purchased_at.min().date()),
        "end": str(o.purchased_at.max().date()),
        "state": "全部",
        "category": "全部",
        "min_orders": 100,
    }


class Response:
    status_code = 200

    def __init__(self, data):
        self.data = data

    def json(self):
        return self.data


class FakeAPI:
    def __init__(self, params=None, missing_usage=False):
        self.calls = []
        self.params = params or {"intent": "ranking", "group": "category", "metric": "low_orders", "limit": 5}
        self.missing = missing_usage

    def __call__(self, url, **kwargs):
        payload = kwargs["json"]
        self.calls.append(payload)
        assert payload["enable_thinking"] is False and payload["stream"] is False
        assert kwargs["allow_redirects"] is False
        if "tools" in payload:
            message = {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "test_call",
                        "type": "function",
                        "function": {"name": "analyze", "arguments": json.dumps(self.params)},
                    }
                ],
            }
        else:
            message = {
                "role": "assistant",
                "content": json.dumps(
                    {
                        "explanation": "低评分在不同品类间分布不均，应结合订单规模检查。",
                        "next_steps": ["查看相关订单原文。"],
                        "limitations": "仅为历史关联，不判定责任。",
                    },
                    ensure_ascii=False,
                ),
            }
        return Response(
            {
                "choices": [{"message": message, "finish_reason": "stop"}],
                "usage": None if self.missing else {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150},
            }
        )


def make_client(store, policy, api):
    return GuardedClient(
        Settings("FAKE_SECRET", "https://dashscope.aliyuncs.com/compatible-mode/v1", "qwen-plus"), policy, store, api
    )


def test_no_secrets_in_repr():
    assert "FAKE_SECRET" not in repr(Settings("FAKE_SECRET", "https://example.com", "qwen-plus"))


def test_local_budget_blocks_before_network(store, policy):
    policy["total_token_budget"] = 10
    api = FakeAPI()
    job = store.job("x")
    with pytest.raises(BudgetError):
        make_client(store, policy, api).call([{"role": "user", "content": "hello"}], job, "plan", [])
    assert not api.calls and store.snapshot()["requests"] == 0


@pytest.mark.parametrize("budget", ["daily_token_budget", "question_token_budget"])
def test_daily_and_question_budget(store, policy, budget):
    policy[budget] = 10
    api = FakeAPI()
    job = store.job("x")
    with pytest.raises(BudgetError):
        make_client(store, policy, api).call([{"role": "user", "content": "hi"}], job, "plan")
    assert not api.calls


def test_timeout_preserves_reservation(store, policy):
    hits = []

    def fail(*args, **kwargs):
        hits.append(1)
        raise requests.Timeout()

    client = make_client(store, policy, fail)
    with pytest.raises(ModelError):
        client.call([{"role": "user", "content": "hi"}], store.job("x"), "plan")
    assert len(hits) == 1 and store.snapshot()["unconfirmed_reserved_tokens"] > 0


def test_no_scope_broadening(data, scope):
    scope = dict(scope, state="SP")
    with pytest.raises(ToolError):
        execute_tool({"intent": "summary", "state": "RJ"}, *data, scope)
    with pytest.raises(ToolError):
        execute_tool({"intent": "summary", "start": "2010-01-01"}, *data, scope)
    with pytest.raises(ToolError):
        execute_tool({"intent": "summary", "sql": "DROP TABLE x"}, *data, scope)


def test_state_and_group_filters(data, scope):
    r = execute_tool({"intent": "ranking", "group": "state", "state": "SP", "metric": "orders"}, *data, scope)
    assert len(r["rows"]) == 1 and r["rows"][0]["group"] == "SP"


def test_low_rate_ranking_has_denominator(data, scope):
    r = execute_tool({"intent": "ranking", "group": "category", "metric": "low_rate", "limit": 10}, *data, scope)
    assert all(row["rated_orders"] >= 100 for row in r["rows"])
    assert [x["low_rate"] for x in r["rows"]] == sorted([x["low_rate"] for x in r["rows"]], reverse=True)


def test_all_tools_serializable(data, scope):
    for intent in ["summary", "trend", "status", "delivery", "ratings", "payment", "repeat", "diagnostic"]:
        r = execute_tool({"intent": intent}, *data, scope)
        json_text(r)


def test_multiple_calls_limit(store, policy):
    job = store.job("x")
    for phase in ["plan", "answer"]:
        req = store.reserve(job, phase, 100, policy)
        store.settle(req, {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20})
    with pytest.raises(BudgetError):
        store.reserve(job, "answer", 100, policy)


def test_beijing_url_normalization(tmp_path, monkeypatch):
    for key in ["LLM_API_KEY", "LLM_BASE_URL", "LLM_MODEL"]:
        monkeypatch.delenv(key, raising=False)
    (tmp_path / ".env").write_text(
        "LLM_API_KEY=FAKE_SECRET\nLLM_BASE_URL=https://ws-test.cn-beijing.maas.aliyuncs.com/api/v1\nLLM_MODEL=qwen-plus",
        encoding="utf-8",
    )
    settings = read_settings(tmp_path)
    assert settings.base_url.endswith("/compatible-mode/v1")


def test_customer_low_order_ranking(data, scope):
    r = execute_tool({"intent": "ranking", "group": "customer", "metric": "low_orders", "limit": 10}, *data, scope)
    assert len(r["rows"]) == 10
    o = data[0]
    expected = o.groupby("customer_unique_id").low_score.sum().sort_values(ascending=False).head(10).tolist()
    assert [x["low_orders"] for x in r["rows"]] == expected
    assert all(x["group"] in set(o.customer_unique_id) for x in r["rows"])
    assert r["rows"][0]["orders"] < 100


def test_customer_rate_retains_denominator(data, scope):
    r = execute_tool({"intent": "ranking", "group": "customer", "metric": "low_rate", "limit": 10}, *data, scope)
    assert all(x["rated_orders"] >= 100 for x in r["rows"])


def test_topic_catalog_and_rfm(data, scope):
    from analysis_tools import TOPICS
    from deep_analytics import customer_frame

    assert len(TOPICS) == 40
    r = execute_tool({"intent": "topic", "topic": "RFM结构"}, *data, scope)
    expected = customer_frame(data[0], scope["end"])
    assert sum(x["买家数"] for x in r["rows"]) == len(expected)
    assert sum(x["已送达订单"] for x in r["rows"]) == int(data[0].order_status.eq("delivered").sum())
    with pytest.raises(ToolError):
        execute_tool({"intent": "topic", "topic": "随便执行SQL"}, *data, scope)


def test_topic_repeat_and_scope(data, scope):
    from analytics import select_orders
    from deep_analytics import repeat_horizons

    r = execute_tool({"intent": "topic", "topic": "多观察期复购", "state": "SP"}, *data, scope)
    o = select_orders(data[0], scope["start"], scope["end"], "SP", "全部")
    expected = repeat_horizons(o, scope["end"])
    assert [x["成熟买家"] for x in r["rows"]] == expected["成熟买家"].tolist()
    assert [x["观察期（天）"] for x in r["rows"]] == [7, 30, 60, 90]


def test_repeat_topic_conflict_does_not_silently_use_30_days(data, scope):
    r = execute_tool({"intent": "repeat", "topic": "多观察期复购"}, *data, scope)
    assert r["intent"] == "topic"
    assert [x["观察期（天）"] for x in r["rows"]] == [7, 30, 60, 90]


def test_no_daily_request_limit_with_token_guards(store, policy):
    policy["max_calls_per_day"] = None
    for n in range(25):
        req = store.reserve(store.job(str(n)), "plan", 2, policy)
        store.settle(req, {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2})
    assert store.snapshot()["today_requests"] == 25
    policy["daily_token_budget"] = 50
    with pytest.raises(BudgetError):
        store.reserve(store.job("over-tokens"), "plan", 2, policy)


def test_optional_daily_request_limit_still_supported(store, policy):
    policy["max_calls_per_day"] = 1
    req = store.reserve(store.job("one"), "plan", 2, policy)
    store.settle(req, {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2})
    with pytest.raises(BudgetError):
        store.reserve(store.job("two"), "plan", 2, policy)


@pytest.mark.parametrize("model", ["qwen-plus", "qwen-max", "qwen3.5-plus", "configured-model-name"])
def test_configured_model_is_not_restricted_to_qwen_plus(tmp_path, monkeypatch, model):
    for key in ["LLM_API_KEY", "LLM_BASE_URL", "LLM_MODEL"]:
        monkeypatch.delenv(key, raising=False)
    (tmp_path / ".env").write_text(
        "LLM_API_KEY=FAKE_SECRET\nLLM_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1\nLLM_MODEL=" + model,
        encoding="utf-8",
    )
    assert read_settings(tmp_path).model == model


def test_actual_request_uses_configured_model(store, policy):
    api = FakeAPI()
    settings = Settings("FAKE_SECRET", "https://dashscope.aliyuncs.com/compatible-mode/v1", "configured-model-name")
    GuardedClient(settings, policy, store, api).call(
        [{"role": "user", "content": "hello"}], store.job("model-selection"), "answer", auto_tools=True
    )
    assert api.calls[0]["model"] == "configured-model-name"

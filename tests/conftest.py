"""测试默认离线：真实本地数据、MCP 与 HTTP 可用，外部模型请求必须显式模拟。"""

from urllib.parse import urlsplit

import httpx
import pytest
import requests


def _local(url):
    return urlsplit(str(url)).hostname in {"127.0.0.1", "localhost", "::1"}


@pytest.fixture(autouse=True)
def no_paid_network(monkeypatch):
    """防止回归脚本遗漏模型替身后悄悄消耗用户额度。"""
    request = requests.Session.request
    send = httpx.Client.send
    async_send = httpx.AsyncClient.send

    def local_request(session, method, url, *args, **kwargs):
        if not _local(url):
            raise AssertionError("离线测试禁止外网请求，请注入模型或外部数据替身。")
        return request(session, method, url, *args, **kwargs)

    def local_send(client, request, *args, **kwargs):
        if not _local(request.url):
            raise AssertionError("离线测试禁止外网请求，请注入替身。")
        return send(client, request, *args, **kwargs)

    async def local_async_send(client, request, *args, **kwargs):
        if not _local(request.url):
            raise AssertionError("离线测试禁止外网请求，请注入替身。")
        return await async_send(client, request, *args, **kwargs)

    monkeypatch.setattr(requests.Session, "request", local_request)
    monkeypatch.setattr(httpx.Client, "send", local_send)
    monkeypatch.setattr(httpx.AsyncClient, "send", local_async_send)


@pytest.fixture(autouse=True)
def isolate_default_state_stores(monkeypatch, tmp_path):
    """即使测试忘记注入数据库，也不得写入用户的会话、任务或模型用量台账。"""
    from pathlib import Path

    from agent_runtime.task_store import TaskStore
    from conversation_store import ConversationStore
    from llm_runtime import ROOT, UsageStore

    def isolated_initializer(cls, filename):
        original = cls.__init__
        live = ROOT / "data/database" / filename
        temporary = tmp_path / filename

        def initialize(instance, path=None):
            requested = Path(path) if path is not None else live
            return original(instance, temporary if requested.resolve() == live.resolve() else requested)

        return initialize

    for cls, filename in [
        (UsageStore, "llm_usage.sqlite"),
        (ConversationStore, "ui_conversations.sqlite"),
        (TaskStore, "agent_tasks.sqlite"),
    ]:
        monkeypatch.setattr(cls, "__init__", isolated_initializer(cls, filename))
    monkeypatch.setenv("OLIST_MCP_LOG_DIR", str(tmp_path / "mcp_logs"))
    # Default tests must not read/write the user's Redis cache. Redis unit tests inject a fake client.
    import dashboard_cache

    monkeypatch.setenv("OLIST_REDIS_ENABLED", "0")
    dashboard_cache.dashboard_cache.cache_clear()


@pytest.fixture(autouse=True)
def isolated_test_policy(monkeypatch):
    """Tests use a synthetic grant, never read/write a user's active budget or call a real model."""
    import json
    from pathlib import Path

    import budget_policy
    from llm_runtime import ROOT

    original = budget_policy.synchronize_policy

    def policy(root):
        if Path(root).resolve() == ROOT:
            value = json.loads((ROOT / "configs/llm_budget.example.json").read_text(encoding="utf-8"))
            return dict(value, enabled=True, daily_token_budget=1000000, total_token_budget=10000000)
        return original(root)

    monkeypatch.setattr(budget_policy, "synchronize_policy", policy)

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
from budget_policy import set_daily_budget, synchronize_policy
from llm_runtime import ROOT, BudgetError, UsageStore, read_policy


def setup_policy(tmp_path):
    p = json.loads((ROOT / "configs/llm_budget.example.json").read_text(encoding="utf-8"))
    p.update(
        enabled=True,
        total_token_budget=630000,
        daily_token_budget=20000,
        daily_token_budget_overrides={"2026-11-29": 300000, "2026-11-30": 300000},
    )
    p["budget_sync"] = {
        "enabled": True,
        "default_counted": 20000,
        "daily_counted": {"2026-11-29": 300000},
        "adjustments": [],
    }
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/llm_budget.json").write_text(json.dumps(p), encoding="utf-8")
    return p


def test_daily_grant_adds_to_total_exactly_once(tmp_path):
    setup_policy(tmp_path)
    assert synchronize_policy(tmp_path)["total_token_budget"] == 930000
    for _ in range(5):
        assert synchronize_policy(tmp_path)["total_token_budget"] == 930000
    p = json.loads((tmp_path / "configs/llm_budget.json").read_text(encoding="utf-8"))
    assert len(p["budget_sync"]["adjustments"]) == 1 and p["budget_sync"]["daily_counted"]["2026-11-30"] == 300000


def test_raise_by_delta_new_day_and_high_water_prevent_double_grants(tmp_path):
    setup_policy(tmp_path)
    synchronize_policy(tmp_path)
    assert set_daily_budget(tmp_path, "2026-11-30", 400000)["total_token_budget"] == 1030000
    assert set_daily_budget(tmp_path, "2026-11-30", 400000)["total_token_budget"] == 1030000
    assert set_daily_budget(tmp_path, "2026-11-30", 200000)["total_token_budget"] == 1030000
    assert set_daily_budget(tmp_path, "2026-11-30", 300000)["total_token_budget"] == 1030000
    assert set_daily_budget(tmp_path, "2026-12-01", 100000)["total_token_budget"] == 1130000


def test_manual_daily_override_edit_is_synchronized_by_read_policy(tmp_path, monkeypatch):
    setup_policy(tmp_path)
    monkeypatch.setattr("llm_runtime.day_now", lambda: "2026-11-30")
    assert read_policy(tmp_path)["daily_token_budget"] == 300000
    path = tmp_path / "configs/llm_budget.json"
    p = json.loads(path.read_text())
    p["daily_token_budget_overrides"]["2026-11-30"] = 450000
    path.write_text(json.dumps(p), encoding="utf-8")
    actual = read_policy(tmp_path)
    assert actual["daily_token_budget"] == 450000 and actual["total_token_budget"] == 1080000
    assert read_policy(tmp_path)["total_token_budget"] == 1080000


def test_parallel_readers_do_not_multiply_budget(tmp_path):
    setup_policy(tmp_path)
    with ThreadPoolExecutor(max_workers=8) as pool:
        policies = list(pool.map(lambda _: synchronize_policy(tmp_path), range(16)))
    assert all(p["total_token_budget"] == 930000 for p in policies)
    assert len(synchronize_policy(tmp_path)["budget_sync"]["adjustments"]) == 1


def test_default_limit_increase_is_counted_once_without_date_rollover_grants(tmp_path):
    setup_policy(tmp_path)
    synchronize_policy(tmp_path)
    path = tmp_path / "configs/llm_budget.json"
    p = json.loads(path.read_text())
    p["daily_token_budget"] = 30000
    path.write_text(json.dumps(p), encoding="utf-8")
    assert synchronize_policy(tmp_path)["total_token_budget"] == 940000
    assert synchronize_policy(tmp_path)["total_token_budget"] == 940000


def test_invalid_daily_update_does_not_change_authorization(tmp_path):
    setup_policy(tmp_path)
    before = (tmp_path / "configs/llm_budget.json").read_text()
    with pytest.raises(ValueError):
        set_daily_budget(tmp_path, "not-a-date", 300000)
    with pytest.raises(ValueError):
        set_daily_budget(tmp_path, "2026-12-01", -1)
    assert (tmp_path / "configs/llm_budget.json").read_text() == before


def test_project_budget_error_names_limit_remaining_and_request_reservation(tmp_path):
    setup_policy(tmp_path)
    p = read_policy(tmp_path)
    p["total_token_budget"] = 200
    store = UsageStore(tmp_path / "usage.sqlite")
    job = store.job("test")
    first = store.reserve(job, "answer", 100, p)
    store.settle(first, {"prompt_tokens": 40, "completion_tokens": 10, "total_tokens": 50})
    with pytest.raises(BudgetError) as caught:
        store.reserve(job, "answer", 200, p)
    assert "项目累计预算不足" in str(caught.value) and "150" in str(caught.value) and "200" in str(caught.value)
    assert store.snapshot()["confirmed_tokens"] == 50 and store.snapshot()["requests"] == 1

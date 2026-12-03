"""Synchronize explicit daily budget grants into cumulative project authorization."""

import json
import os
import sqlite3
import tempfile
import time
from datetime import datetime
from pathlib import Path


def _path(root):
    return Path(root) / "configs/llm_budget.json"


def _read(root):
    return json.loads(_path(root).read_text(encoding="utf-8-sig"))


def _write(root, policy):
    path = _path(root)
    name = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, prefix=".budget-", suffix=".tmp", delete=False
        ) as f:
            name = f.name
            json.dump(policy, f, ensure_ascii=False, indent=2)
            f.write("\n")
        for attempt in range(4):
            try:
                os.replace(name, path)
                name = None
                return
            except PermissionError:
                if attempt == 3:
                    raise
                time.sleep(0.02)
    finally:
        if name:
            Path(name).unlink(missing_ok=True)


def _positive(value):
    return type(value) is int and value > 0


def _apply(policy):
    sync = policy.get("budget_sync", {})
    if not isinstance(sync, dict):
        raise ValueError("预算同步配置必须是对象。")
    if not sync.get("enabled", False):
        return False
    if not _positive(policy.get("total_token_budget")) or not _positive(policy.get("daily_token_budget")):
        raise ValueError("预算必须为正整数。")
    overrides = policy.get("daily_token_budget_overrides", {})
    if not isinstance(overrides, dict):
        raise ValueError("每日预算覆盖配置必须为日期映射。")
    counted = sync.setdefault("daily_counted", {})
    if not isinstance(counted, dict):
        raise ValueError("已计入的每日额度必须为日期映射。")
    for day, limit in list(overrides.items()) + list(counted.items()):
        try:
            datetime.strptime(day, "%Y-%m-%d")
        except (TypeError, ValueError):
            raise ValueError("预算日期必须为YYYY-MM-DD。") from None
        if type(limit) is not int or limit < 0 or day in overrides and not _positive(overrides[day]):
            raise ValueError("每日预算必须为正整数。")
    default_counted = sync.get("default_counted", policy["daily_token_budget"])
    if type(default_counted) is not int or default_counted < 0:
        raise ValueError("默认已计入额度无效。")
    changes = []
    if policy["daily_token_budget"] > default_counted:
        changes.append(
            {
                "source": "default_daily",
                "previous_counted": default_counted,
                "new_limit": policy["daily_token_budget"],
                "delta": policy["daily_token_budget"] - default_counted,
            }
        )
        sync["default_counted"] = policy["daily_token_budget"]
    for day, limit in overrides.items():
        previous = counted.get(day, 0)
        if limit > previous:
            changes.append({"source": day, "previous_counted": previous, "new_limit": limit, "delta": limit - previous})
            counted[day] = limit
    if not changes:
        return False
    delta = sum(x["delta"] for x in changes)
    policy["total_token_budget"] += delta
    sync.setdefault("adjustments", []).append(
        {"delta": delta, "total_after": policy["total_token_budget"], "changes": changes}
    )
    return True


def _locked(root, update=None):
    directory = Path(root) / "data/database"
    directory.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(directory / "budget_policy_lock.sqlite", timeout=30) as connection:
        connection.execute("CREATE TABLE IF NOT EXISTS policy_lock(id INTEGER PRIMARY KEY)")
        connection.execute("BEGIN IMMEDIATE")
        try:
            policy = _read(root)
            if update:
                update(policy)
            changed = _apply(policy)
            if update or changed:
                _write(root, policy)
            connection.commit()
            return policy
        except BaseException:
            connection.rollback()
            raise


def synchronize_policy(root):
    policy = _read(root)
    if not policy.get("budget_sync", {}).get("enabled", False):
        return policy
    return _locked(root)


def set_daily_budget(root, day, limit):
    try:
        datetime.strptime(day, "%Y-%m-%d")
    except (TypeError, ValueError):
        raise ValueError("预算日期必须为YYYY-MM-DD。") from None
    if not _positive(limit):
        raise ValueError("每日限额必须为正整数。")

    def update(policy):
        sync = policy.setdefault("budget_sync", {})
        if not sync.get("enabled", False):
            sync.update(
                enabled=True,
                default_counted=policy["daily_token_budget"],
                daily_counted=dict(policy.get("daily_token_budget_overrides", {})),
                adjustments=[],
            )
        policy.setdefault("daily_token_budget_overrides", {})[day] = limit

    return _locked(root, update)

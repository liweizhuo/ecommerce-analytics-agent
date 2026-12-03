"""Configured chat-completions client with atomic token reservations; never logs credentials."""

import json
import os
import sqlite3
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo

import requests
from execution_limits import current_limits

ROOT = Path(__file__).resolve().parents[1]


class BudgetError(RuntimeError):
    pass


class ModelError(RuntimeError):
    pass


class ConfigError(RuntimeError):
    pass


def json_text(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def day_now():
    return datetime.now(ZoneInfo("Asia/Shanghai")).date().isoformat()


@dataclass(frozen=True)
class Settings:
    api_key: str = field(repr=False)
    base_url: str = ""
    model: str = "qwen-plus"

    def __repr__(self):
        return f"Settings(model={self.model!r}, configured={bool(self.api_key)})"


def read_settings(root=ROOT):
    """读取本地配置及显式环境覆盖；使用实际模型名，不在代码里锁定单一型号。"""
    values = {}
    path = root / ".env"
    if path.exists():
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in ['"', "'"]:
                value = value[1:-1]
            values[key] = value
    for key in ["LLM_API_KEY", "LLM_BASE_URL", "LLM_MODEL"]:
        if os.environ.get(key):
            values[key] = os.environ[key]
    if any(not values.get(k) for k in ["LLM_API_KEY", "LLM_BASE_URL", "LLM_MODEL"]):
        raise ConfigError("本地模型配置不完整，请填写.env中的三个LLM字段。")
    base = values["LLM_BASE_URL"].rstrip("/")
    url = urlsplit(base)
    host = url.hostname or ""
    allowed = host == "dashscope.aliyuncs.com" or host.endswith(".cn-beijing.maas.aliyuncs.com")
    if allowed and url.path in ["", "/api/v1", "/v1", "/compatible-mode/v1/chat/completions"]:
        url = url._replace(path="/compatible-mode/v1")
        base = url.geturl()
    if (
        url.scheme != "https"
        or not allowed
        or url.username
        or url.password
        or url.query
        or url.fragment
        or url.port not in [None, 443]
        or url.path != "/compatible-mode/v1"
    ):
        raise ConfigError("本阶段仅允许百炼北京地域的HTTPS兼容接口，请核对基础地址。")
    return Settings(values["LLM_API_KEY"], base, values["LLM_MODEL"])


def read_policy(root=ROOT):
    """加载授权额度及当日覆盖。只同步已经配置的授权，不清零实际用量或不确定预留。"""
    from budget_policy import synchronize_policy

    try:
        p = synchronize_policy(root)
    except ValueError as exc:
        raise ConfigError(str(exc)) from None
    overrides = p.get("daily_token_budget_overrides", {})
    if not isinstance(overrides, dict):
        raise ConfigError("每日预算覆盖配置必须为日期映射。")
    for override_day, limit in overrides.items():
        try:
            datetime.strptime(override_day, "%Y-%m-%d")
        except (TypeError, ValueError):
            raise ConfigError("预算覆盖日期必须为YYYY-MM-DD。") from None
        if type(limit) is not int or limit <= 0:
            raise ConfigError("日期预算必须为正整数。")
    if day_now() in overrides:
        p["daily_token_budget"] = overrides[day_now()]
    if p.get("enable_thinking") is not False or p.get("batch_comment_analysis_enabled") is not False:
        raise ConfigError("本阶段必须关闭思考和批量评论处理。")
    for k in [
        "total_token_budget",
        "daily_token_budget",
        "question_token_budget",
        "max_calls_per_question",
        "planner_output_tokens",
        "answer_output_tokens",
        "max_input_bytes_per_call",
        "protocol_reserve_tokens",
    ]:
        if type(p.get(k)) is not int or p[k] <= 0:
            raise ConfigError("预算配置存在无效正整数。")
    if p.get("max_calls_per_day") is not None and (
        type(p["max_calls_per_day"]) is not int or p["max_calls_per_day"] <= 0
    ):
        raise ConfigError("每日调用次数应为空或正整数。")
    p["max_input_bytes_per_call"] = current_limits().input_bytes
    return p


class UsageStore:
    def __init__(self, path=None):
        self.path = Path(path or ROOT / "data/database/llm_usage.sqlite")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as c:
            c.executescript("""PRAGMA journal_mode=WAL;
   CREATE TABLE IF NOT EXISTS jobs(id TEXT PRIMARY KEY,question_hash TEXT NOT NULL,created REAL NOT NULL);
   CREATE TABLE IF NOT EXISTS calls(id TEXT PRIMARY KEY,job_id TEXT NOT NULL,day TEXT NOT NULL,phase TEXT NOT NULL,state TEXT NOT NULL,reserved INTEGER NOT NULL,input_tokens INTEGER,output_tokens INTEGER,total_tokens INTEGER,created REAL NOT NULL);
   CREATE TABLE IF NOT EXISTS cache(fingerprint TEXT PRIMARY KEY,result_json TEXT NOT NULL,created REAL NOT NULL);
   """)

    def connect(self):
        return sqlite3.connect(str(self.path), timeout=10)

    def job(self, question_hash):
        job = uuid.uuid4().hex
        with self.connect() as c:
            c.execute("INSERT INTO jobs VALUES(?,?,?)", (job, question_hash, time.time()))
        return job

    def snapshot(self):
        with self.connect() as c:
            row = c.execute(
                "SELECT coalesce(sum(CASE WHEN state='ok' THEN total_tokens ELSE 0 END),0),coalesce(sum(CASE WHEN state!='ok' THEN reserved ELSE 0 END),0),count(*) FROM calls"
            ).fetchone()
            daily = c.execute(
                "SELECT coalesce(sum(coalesce(total_tokens,reserved)),0),count(*),coalesce(sum(CASE WHEN state='ok' THEN total_tokens ELSE 0 END),0),coalesce(sum(CASE WHEN state!='ok' THEN reserved ELSE 0 END),0) FROM calls WHERE day=?",
                (day_now(),),
            ).fetchone()
            cache = c.execute("SELECT count(*) FROM cache").fetchone()[0]
        return {
            "confirmed_tokens": row[0],
            "unconfirmed_reserved_tokens": row[1],
            "budget_committed": row[0] + row[1],
            "requests": row[2],
            "today_committed": daily[0],
            "today_requests": daily[1],
            "today_confirmed_tokens": daily[2],
            "today_reserved_tokens": daily[3],
            "cached_answers": cache,
        }

    def reserve(self, job, phase, tokens, policy):
        """以 SQLite 事务原子预留：项目、日和同题共享额度，防止并发 Agent 同时越额。"""
        if not policy.get("enabled"):
            raise BudgetError("模型调用已在预算配置中关闭。")
        if type(tokens) is not int or tokens <= 0:
            raise BudgetError("无效预留预算。")
        c = self.connect()
        try:
            c.execute("BEGIN IMMEDIATE")
            # All workers share this job. Unknown receipts stop future reservations;
            # normal in-flight (reserved) calls remain compatible with parallel work.
            if c.execute("SELECT 1 FROM calls WHERE job_id=? AND state='unknown' LIMIT 1", (job,)).fetchone():
                raise ModelError("本次调查存在未确认的模型用量，已保留预留并停止后续请求。")
            total = c.execute("SELECT coalesce(sum(coalesce(total_tokens,reserved)),0) FROM calls").fetchone()[0]
            daily, day_calls = c.execute(
                "SELECT coalesce(sum(coalesce(total_tokens,reserved)),0),count(*) FROM calls WHERE day=?", (day_now(),)
            ).fetchone()
            task, task_calls = c.execute(
                "SELECT coalesce(sum(coalesce(total_tokens,reserved)),0),count(*) FROM calls WHERE job_id=?", (job,)
            ).fetchone()
            if total + tokens > policy["total_token_budget"]:
                raise BudgetError(
                    f"项目累计预算不足：已计入 {total:,} / {policy['total_token_budget']:,} Token，剩余 {max(0, policy['total_token_budget'] - total):,}；本步需预留 {tokens:,}，未发起请求。"
                )
            if daily + tokens > policy["daily_token_budget"]:
                raise BudgetError(
                    f"今日已计入 {daily:,} Token，剩余 {max(0, policy['daily_token_budget'] - daily):,}；下一次请求需保守预留 {tokens:,} Token，超过剩余额度，未发起请求。"
                )
            if task + tokens > policy["question_token_budget"]:
                raise BudgetError("本问题预计用量超出预算，已停止后续调用。")
            if task_calls >= policy["max_calls_per_question"] or (
                policy.get("max_calls_per_day") is not None and day_calls >= policy["max_calls_per_day"]
            ):
                raise BudgetError("达到模型调用次数上限。")
            request_id = uuid.uuid4().hex
            c.execute(
                "INSERT INTO calls VALUES(?,?,?,?,?,?,NULL,NULL,NULL,?)",
                (request_id, job, day_now(), phase, "reserved", tokens, time.time()),
            )
            c.commit()
            return request_id
        except BaseException:
            c.rollback()
            raise
        finally:
            c.close()

    def settle(self, request_id, usage):
        # Missing or invalid provider usage is never interpreted as zero usage.
        """优先按服务商 usage 回执结算；缺少可信回执时保留预留，不能假装未消耗。"""
        valid = isinstance(usage, dict) and all(
            type(usage.get(k)) is int and usage[k] >= 0 for k in ["prompt_tokens", "completion_tokens", "total_tokens"]
        )
        valid = (
            valid and usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"] if valid else False
        )
        with self.connect() as c:
            if valid:
                c.execute(
                    "UPDATE calls SET state='ok',input_tokens=?,output_tokens=?,total_tokens=? WHERE id=? AND state='reserved'",
                    (usage["prompt_tokens"], usage["completion_tokens"], usage["total_tokens"], request_id),
                )
            else:
                c.execute("UPDATE calls SET state='unknown' WHERE id=? AND state='reserved'", (request_id,))
        return valid

    def job_usage(self, job):
        with self.connect() as c:
            r = c.execute(
                "SELECT coalesce(sum(CASE WHEN state='ok' THEN total_tokens ELSE 0 END),0),coalesce(sum(CASE WHEN state!='ok' THEN reserved ELSE 0 END),0) FROM calls WHERE job_id=?",
                (job,),
            ).fetchone()
        return {"confirmed_tokens": r[0], "unconfirmed_reserved_tokens": r[1]}

    def cached(self, fingerprint, ttl):
        with self.connect() as c:
            r = c.execute("SELECT result_json,created FROM cache WHERE fingerprint=?", (fingerprint,)).fetchone()
        return json.loads(r[0]) if r and time.time() - r[1] <= ttl else None

    def cache_put(self, fingerprint, result):
        with self.connect() as c:
            c.execute("INSERT OR REPLACE INTO cache VALUES(?,?,?)", (fingerprint, json_text(result), time.time()))


class GuardedClient:
    def __init__(self, settings, policy, store, transport=None):
        self.settings = settings
        self.policy = policy
        self.store = store
        self.transport = transport or requests.post

    def call(self, messages, job, phase, tools=None, *, auto_tools=False):
        maximum = self.policy["planner_output_tokens"] if phase == "plan" else self.policy["answer_output_tokens"]
        payload = {
            "model": self.settings.model,
            "messages": messages,
            "enable_thinking": False,
            "stream": False,
            "max_tokens": maximum,
            "temperature": 0,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = (
                "auto" if auto_tools else {"type": "function", "function": {"name": tools[0]["function"]["name"]}}
            )
            payload["parallel_tool_calls"] = current_limits().tools_per_step > 1
        elif not auto_tools:
            payload["response_format"] = {"type": "json_object"}
        input_bytes = len(json_text({"messages": messages, "tools": tools}).encode("utf-8"))
        if input_bytes > self.policy["max_input_bytes_per_call"]:
            limit = self.policy["max_input_bytes_per_call"]
            raise BudgetError(
                f"本次输入 {input_bytes:,} 字节，超过项目单次输入上限 {limit:,} 字节（包含提示词、工具说明和查询结果），未发起模型请求。"
            )
        # UTF-8 bytes + protocol allowance is a deliberately conservative estimate, not a vendor tokenizer.
        reserved = input_bytes + self.policy["protocol_reserve_tokens"] + maximum
        request_id = self.store.reserve(job, phase, reserved, self.policy)
        try:
            response = self.transport(
                self.settings.base_url + "/chat/completions",
                headers={"Authorization": "Bearer " + self.settings.api_key, "Content-Type": "application/json"},
                json=payload,
                timeout=(10, self.policy["request_timeout_seconds"]),
                allow_redirects=False,
            )
            if response.status_code != 200:
                self.store.settle(request_id, None)
                code = response.status_code
                if code in [401, 403]:
                    raise ModelError("模型鉴权或权限检查失败。请核对北京地域密钥与模型权限；未自动重试。")
                if code == 429:
                    raise ModelError("服务商限流或额度不足；未自动重试。")
                raise ModelError(f"模型服务返回HTTP {code}；未自动重试。")
            data = response.json()
            confirmed = self.store.settle(request_id, data.get("usage"))
            if not confirmed:
                raise ModelError("服务商未返回可核实的Token用量，已保留预算并停止后续调用。")
            if self.store.snapshot()["budget_committed"] > self.policy["total_token_budget"]:
                raise BudgetError("实际用量超过本地预估，已停止后续调用。")
            if data.get("choices", [{}])[0].get("finish_reason") == "length":
                raise ModelError("模型输出达到长度限制；已停止，不自动追加请求。")
            return data
        except (BudgetError, ModelError):
            raise
        except Exception:
            self.store.settle(request_id, None)
            raise ModelError("模型请求超时或响应异常，消耗未确认部分保留预算；未自动重试。") from None

"""原生 Studio 的数据/会话服务，不包含 HTTP 或浏览器表现层。

看板只访问本地事实表；只有 ask() 才允许调用 Agent。调用者可注入会话库和 Agent，
测试因此能够通过同一条实际服务链路验证连续对话，同时禁止外部模型请求。
"""

import asyncio
import copy
import hashlib
import json
import threading
import uuid
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

from analytics import CATEGORIES, MODULES, observations, summary
from conversation_checkpoint import checkpoint_request, recover_completed
from conversation_store import ConversationStore
from dashboard_cache import cache_key, dashboard_cache, snapshot_version
from data_tools import frames, source, validate_scope
from deep_analytics import deep_sections
from llm_runtime import UsageStore, read_policy
from unified_agent import new_state, run


def style_figure(figure):
    colors = ["#80A8FF", "#B39AF4", "#F0B67F", "#79CEC4", "#F094AF", "#94ACCC"]
    semantic = {
        "中位数": "#80A8FF",
        "P90": "#B39AF4",
        "低评分": "#F094AF",
        "延迟": "#F0B67F",
        "取消": "#F094AF",
        "不可供货": "#F0B67F",
        "已送达": "#79CEC4",
        "对比期": "#9BA8B8",
        "本期": "#80A8FF",
    }
    for index, trace in enumerate(figure.data):
        name = str(trace.name or "")
        color = next(
            (value for key, value in semantic.items() if key in name),
            colors[sum(map(ord, name)) % len(colors)] if name else colors[index % len(colors)],
        )
        if hasattr(trace, "marker") and (trace.marker.color is None or isinstance(trace.marker.color, str)):
            trace.marker.color = color
        if hasattr(trace, "line") and (trace.line.color is None or isinstance(trace.line.color, str)):
            trace.line.color = color
        if trace.type == "heatmap":
            trace.colorscale = [[0, "#15233B"], [0.3, "#294B7C"], [0.65, "#547FE0"], [1, "#B6CFFF"]]
    figure.update_layout(
        colorway=colors,
        font={"color": "#93AED3", "size": 12.5},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend={"title_text": ""},
    )
    figure.update_xaxes(gridcolor="#283A55", zerolinecolor="#3D5274", tickfont={"color": "#718DB4", "size": 12.5})
    figure.update_yaxes(gridcolor="#283A55", zerolinecolor="#3D5274", tickfont={"color": "#718DB4", "size": 12.5})
    return figure


def records(df):
    return json.loads(df.to_json(orient="records", date_format="iso", force_ascii=False))


def metadata():
    o, _, _ = source()
    return {
        "modules": MODULES,
        "categories": {"全部": "全部品类", **CATEGORIES},
        "states": ["全部", *sorted(o.customer_state.dropna().unique())],
        "scope": {
            "start": str(o.purchased_at.min().date()),
            "end": str(o.purchased_at.max().date()),
            "state": "全部",
            "category": "全部",
            "min_orders": 100,
        },
    }


def usage():
    u = UsageStore().snapshot()
    p = read_policy()
    return {
        "used": u["today_confirmed_tokens"],
        "limit": p["daily_token_budget"],
        "reserved": u["today_reserved_tokens"],
    }


def chart_json(section):
    """返回可 JSON 序列化的专题图；不再替换函数全局变量以截获 UI 输出。"""
    from presentation import build_section_figure

    figure = build_section_figure(section)
    if figure is None:
        return None
    figure.update_layout(template="plotly_white", margin={"l": 35, "r": 15, "t": 15, "b": 35}, height=360)
    return json.loads(style_figure(figure).to_json())


def _build_dashboard_data(scope, module):
    """在同一个已验证范围内计算总览和四个专题，避免两部分使用不同筛选。"""
    from presentation import ratio_column
    from workspace import DESCRIPTIONS, metrics, primary_charts

    if module not in MODULES:
        raise ValueError("未知专题模块")
    scope, o, i, p = frames(validate_scope(scope))
    sections = deep_sections(module, o, i, p, scope["start"], scope["end"], scope["min_orders"]) if len(o) else []
    overview = {"description": DESCRIPTIONS.get(module, ""), "metrics": [], "charts": [], "observations": []}
    if len(o):
        overview["metrics"] = metrics(module, o, i, p, scope["end"], scope["min_orders"])
        overview["observations"] = observations(module, o, i, p, scope["min_orders"], scope["end"])
        for title, figure, note in primary_charts(module, o, i, p, scope["end"], scope["min_orders"]):
            figure.update_layout(template="plotly_white", margin={"l": 35, "r": 15, "t": 15, "b": 35}, height=350)
            overview["charts"].append(
                {"title": title, "note": note, "figure": json.loads(style_figure(figure).to_json())}
            )
    # pandas handles missing values/dates consistently; never stringify NaN into business facts.
    import pandas as pd

    return {
        "overview": overview,
        "scope": scope,
        "summary": records(pd.DataFrame([summary(o)]))[0],
        "sections": [
            {
                **{k: v for k, v in part.items() if k != "table"},
                "rows": records(part["table"]),
                "column_formats": {str(column): "ratio" for column in part["table"].columns if ratio_column(column)},
                "figure": chart_json(part),
            }
            for part in sections
        ],
    }


_SCOPE_KEYS = ("start", "end", "state", "category", "min_orders")


@lru_cache(maxsize=20)
def _cached_dashboard(module, scope_values):
    """事实表在进程内是只读快照；保留最近20组看板（覆盖10个模块与一组筛选），更新数据后需重启服务。"""
    shared = dashboard_cache()
    if not shared.config.get("enabled"):
        return _build_dashboard_data(dict(zip(_SCOPE_KEYS, scope_values)), module)
    key = cache_key(module, scope_values, snapshot_version(), shared.config["namespace"])
    return shared.get_or_compute(key, lambda: _build_dashboard_data(dict(zip(_SCOPE_KEYS, scope_values)), module))


def dashboard_data(scope, module):
    """每个筛选字段都参与缓存；返回独立副本，调用者不能改坏其他请求的结果。"""
    scope = validate_scope(scope)
    return copy.deepcopy(_cached_dashboard(module, tuple(scope[key] for key in _SCOPE_KEYS)))


class ResourceNotFound(LookupError):
    """业务资源不存在；与缺少 JSON/查询字段的 KeyError 分开映射 HTTP 状态。"""


class StudioService:
    """保存/恢复会话及其证据；同会话串行，不同会话互不锁住模型等待时间。"""

    def __init__(self, store=None, agent=None, usage_reader=None):
        self.store = store if store is not None else ConversationStore()
        self.agent = agent if agent is not None else run
        self.checkpoint_path = (
            Path(str(self.store.path) + ".checkpoints.sqlite") if hasattr(self.store, "path") else None
        )
        self.usage_reader = usage_reader if usage_reader is not None else usage
        self._locks = {}
        self._locks_guard = threading.Lock()

    @contextmanager
    def conversation_lock(self, thread_id):
        with self._locks_guard:
            lock = self._locks.setdefault(thread_id, threading.Lock())
        with lock:
            yield

    @staticmethod
    def display_state(state):
        """旧回答仅在展示副本中局部恢复；不改历史证据、不写台账、不调用模型。"""
        from answer_repair import repair_answer_locally
        from assistant_reporting import blocked_period_answer
        from investigation.bridge import answer_evidence

        state = copy.deepcopy(state)
        for turn in state.get("history", []):
            evidence = turn.get("evidence", {})
            if (
                turn.get("answer_repaired_locally")
                and turn.get("draft_answer")
                and evidence
                and "T0" not in evidence
                and not turn.get("answer_quality")
            ):
                repaired = repair_answer_locally(turn["draft_answer"], answer_evidence(turn), turn.get("question", ""))
                turn["answer"] = blocked_period_answer(evidence) or repaired.answer
                turn["answer_quality"] = repaired.metadata()
                turn["answer_method"] = "restored_analysis_display"
        return state

    def _recover_state(self, thread_id, state):
        if self.checkpoint_path is None or not self.checkpoint_path.exists():
            return state
        recovered = asyncio.run(recover_completed(self.checkpoint_path, thread_id))
        if not recovered:
            return state
        request_id = recovered.get("request_id")
        history = list((state or {}).get("history", []))
        if any(turn.get("request_id") == request_id for turn in history):
            return state
        updated = recovered["conversation"]
        response = recovered["response"]
        response.update(
            request_id=request_id,
            request_fingerprint=recovered.get("request_fingerprint"),
            recovered_from_checkpoint=True,
        )
        response["orchestration"] = {"engine": "langgraph", "steps": recovered["steps"]}
        # A successful checkpoint may precede the history write. Restore that exact
        # completed turn; never execute a pending graph node during a read request.
        updated["history"] = history + [response] if state else list(updated.get("history", [])) + [response]
        self.store.save(thread_id, updated)
        return updated

    def thread(self, thread_id):
        with self.conversation_lock(thread_id):
            state = self._recover_state(thread_id, self.store.load(thread_id))
        if state is None:
            raise ResourceNotFound("会话不存在")
        return self.display_state(state)

    def evidence(self, thread_id, index):
        """依据必须属于指定回答；拒绝 -1 等 Python 负索引，避免串到最后一条回答。"""
        from evidence_view import business_view

        state = self.store.load(thread_id)
        if state is None:
            raise ResourceNotFound("会话不存在")
        if type(index) is not int or not 0 <= index < len(state.get("history", [])):
            raise ValueError("回答索引超出会话范围")
        views = {}
        for reference, data in state["history"][index].get("evidence", {}).items():
            view = business_view(data)
            views[reference] = {**view, "table": records(view["table"]), "more": records(view["more"])}
        return views

    def ask(self, payload):
        """同步 HTTP 工作线程入口；Agent 内部可异步并行，历史仅在这里追加一次。"""
        if not isinstance(payload, dict) or not isinstance(payload.get("question"), str):
            raise ValueError("问题必须是文本")
        question = payload["question"].strip()
        if not 1 <= len(question) <= 300:
            raise ValueError("问题需为1—300字")
        if not isinstance(payload.get("scope"), dict):
            raise ValueError("请提供完整分析范围")
        scope = validate_scope(payload["scope"])
        supplied_id = payload.get("thread_id")
        if supplied_id is not None and not isinstance(supplied_id, str):
            raise ValueError("会话编号必须是文本")
        client_id = payload.get("new_thread_id")
        request_id = payload.get("request_id") or uuid.uuid4().hex
        if not isinstance(request_id, str) or not 1 <= len(request_id) <= 128:
            raise ValueError("请求编号格式无效")
        if client_id is not None and (not isinstance(client_id, str) or not 1 <= len(client_id) <= 128):
            raise ValueError("新会话编号格式无效")
        thread_id = supplied_id or client_id or uuid.uuid4().hex
        context = payload.get("context") or {}
        if not isinstance(context, dict) or context and context.get("module") not in MODULES:
            raise ValueError("未知看板模块")
        fingerprint = hashlib.sha256(
            json.dumps(
                {"question": question, "scope": scope, "context": context}, ensure_ascii=False, sort_keys=True
            ).encode()
        ).hexdigest()
        with self.conversation_lock(thread_id):
            state = self.store.load(thread_id) if supplied_id or client_id else None
            state = self._recover_state(thread_id, state)
            for turn in (state or {}).get("history", []):
                if turn.get("request_id") == request_id:
                    if turn.get("request_fingerprint") != fingerprint:
                        raise ValueError("同一请求编号不能用于不同问题或范围。")
                    replay = copy.deepcopy(turn)
                    replay.update(tokens=0, unconfirmed_tokens=0, checkpoint_replay=True)
                    return {
                        "response": replay,
                        "state": self.display_state(state),
                        "thread_id": thread_id,
                        "usage": self.usage_reader(),
                    }
            if supplied_id and state is None:
                raise ResourceNotFound("会话不存在，请新建分析")
            state = copy.deepcopy(state) if state is not None else new_state(scope)
            if state["scope"] != scope:
                # Preserve old answers with their original evidence, clear only active investigation context.
                state.update(
                    scope=dict(scope),
                    default_scope=dict(scope),
                    seller_id="",
                    last_observation=None,
                    recent_questions=[],
                )
                state.pop("entity_context", None)
                state.pop("entity_focus", None)
                state.pop("reference_binding", None)
            if context:
                state["dashboard_context"] = {
                    "module": context["module"],
                    "topic": str(context.get("topic", "总览"))[:120],
                }
            else:
                state.pop("dashboard_context", None)
            history = list(state.get("history", []))
            if self.checkpoint_path is not None:
                with checkpoint_request(self.checkpoint_path, thread_id, request_id, fingerprint):
                    response, updated = asyncio.run(self.agent(question, state))
            else:
                response, updated = asyncio.run(self.agent(question, state))
            response.update(request_id=request_id, request_fingerprint=fingerprint)
            updated["history"] = history + [response]
            self.store.save(thread_id, updated)
        return {
            "response": response,
            "state": self.display_state(updated),
            "thread_id": thread_id,
            "usage": self.usage_reader(),
        }

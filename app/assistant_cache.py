"""
会话答案缓存。只重用完整回答，模型、接口、数据版本、范围和对象均参与指纹。

缓存命中后仍做来源检查，且不会把旧历史覆盖当前会话。这里没有模型调用或费用计算。
"""

import hashlib
import json

from answer_repair import normalize_references, repair_answer_locally
from answer_scope import with_scope
from answer_validation import is_qualitative_analysis, verify_answer
from assistant_reporting import blocked_period_answer, grounded_fallback
from execution_limits import configuration_fingerprint
from investigation.bridge import answer_evidence


def cache_key(question, state, settings, version, data_version, *, use_snapshot=True):
    """用冻结的请求快照承接返回态；保留追问语义，避免不同历史结果之间误命中。"""
    signature = {
        "version": version,
        "execution_limits": configuration_fingerprint(),
        "question": question,
        "scope": state["scope"],
        "seller": state["seller_id"],
        "entities": state.get("entity_context"),
        "dashboard_context": state.get("dashboard_context"),
        "memory": state.get("memory"),
        "entity_focus": state.get("entity_focus"),
        "request_context": state.get("last_observation"),
        "model": settings.model,
        "endpoint": settings.base_url,
        "data": data_version,
    }
    fingerprint = hashlib.sha256(
        json.dumps(signature, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()
    # Tool execution can itself create/focus entity references. Reuse the original request
    # only when the returned semantic context is unchanged on the next request.
    snapshot = state.get("answer_cache_request", {})
    if use_snapshot and snapshot.get("question") == question and snapshot.get("returned_fingerprint") == fingerprint:
        return snapshot["request_key"]
    return fingerprint


def restore_cached(store, key, ttl, state, question):
    """恢复缓存与当前会话历史；失效的引用降级为已保存的真实事实。"""
    cached = store.cached(key, ttl)
    if cached and "T0" in cached["response"].get("evidence", {}):
        return None  # Legacy mixed-turn entries must be queried again, not replayed.
    if cached:
        cr = cached["response"]
        # Replay the checked/repaired answer, never revert to a rejected original draft.
        candidate = normalize_references(cr["answer"])
        try:
            verify_answer(candidate, answer_evidence(cr), question)
            qualitative = cr.get("answer_method") == "qualitative_analysis_without_query" and is_qualitative_analysis(
                candidate
            )
            cr["answer"] = candidate if cr.get("evidence") or qualitative else grounded_fallback({}, question)
            cr.pop("answer_validation", None)
        except ValueError as exc:
            repaired = repair_answer_locally(candidate, answer_evidence(cr), question)
            cr["answer"] = repaired.answer
            cr["answer_validation"] = str(exc)
            cr["answer_quality"] = repaired.metadata()
            cr["answer_repaired_locally"] = True
    if cached:
        result = cached["response"]
        result["answer"] = blocked_period_answer(result.get("evidence", {})) or result["answer"]
        result.update(cache_hit=True, tokens=0, unconfirmed_tokens=0)
        result["answer"] = with_scope(result["answer"], result.get("evidence", {}))
        cached["state"]["history"] = state["history"]
        if "memory" in state:
            cached["state"]["memory"] = state["memory"]
        cached["state"]["default_scope"] = state["default_scope"]
        return result, cached["state"]
    return None

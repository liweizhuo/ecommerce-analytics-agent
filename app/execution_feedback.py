"""Stable feedback for repeated tools; never turn feedback into another tool result."""


def repeat_feedback(trace, name, args, scope):
    original = next(
        (
            entry
            for entry in reversed(trace)
            if entry.get("tool") == name
            and entry.get("arguments") == args
            and entry.get("scope") == scope
            and not entry.get("reused_request")
            and entry.get("transport") != "host-feedback"
        ),
        {},
    )
    if original.get("evidence_id"):
        return {
            "status": "reused_success",
            "evidence_id": original["evidence_id"],
            "message": "该查询已有本轮结果，可直接引用该证据；是否补查由你决定。",
        }
    return {
        "status": "previous_failure",
        "original_error": original.get("error", "未找到可复用结果"),
        "message": "按真实表结构修正查询；已有其他证据可以继续分析。",
    }

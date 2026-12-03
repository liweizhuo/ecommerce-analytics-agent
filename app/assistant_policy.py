"""执行阈值由agent_limits统一管理；预算文件只授权额度，不决定场景严宽。"""

from dataclasses import dataclass, fields

from execution_limits import current_limits, current_profile


@dataclass(frozen=True)
class AssistantLimits:
    max_decisions: int
    max_calls: int
    question_tokens: int
    summary_reserve_tokens: int
    input_bytes: int
    answer_tokens: int
    summary_tokens: int

    @classmethod
    def from_policy(cls, policy):
        # Retain validation of legacy metadata, but the new central profiles are authoritative.
        raw = policy.get("assistant", {})
        names = {field.name for field in fields(cls)}
        if not isinstance(raw, dict) or set(raw) - names:
            raise ValueError("assistant 配置包含未知运行上限")
        limits = current_limits()
        if any(type(value) is not int or value <= 0 for value in raw.values()):
            raise ValueError("助手运行上限必须为正整数")
        if raw.get("summary_reserve_tokens", limits.summary_reserve_tokens) >= raw.get(
            "question_tokens", limits.question_tokens
        ):
            raise ValueError("总结预留必须小于单题总额")
        return cls(**{name: getattr(limits, name) for name in names})

    def runtime_policy(self, policy):
        """只应用执行保护，不改每日/累计授权，也不绕过真实台账预留。"""
        return dict(
            policy,
            max_calls_per_question=self.max_calls,
            question_token_budget=self.question_tokens,
            max_input_bytes_per_call=self.input_bytes,
            answer_output_tokens=self.answer_tokens,
            summary_output_tokens=self.summary_tokens,
            execution_profile=current_profile(),
        )

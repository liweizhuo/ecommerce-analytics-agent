"""Offline campaign-budget fixtures; no live evaluation entry points."""

import threading

from llm_runtime import BudgetError, UsageStore


class BatchUsageStore(UsageStore):
    """既有全局额度之外，原子限制本批调用数及已结算/未知/并发预留总量。"""

    def __init__(self, path=None, *, max_calls=20, max_tokens=30000):
        super().__init__(path)
        self.batch_lock = threading.RLock()
        self.batch_costs = {}
        self.max_calls = max_calls
        self.max_tokens = max_tokens
        self.blocked_reason = None

    def reserve(self, job, phase, tokens, policy):
        with self.batch_lock:
            # Keep the diagnostic for the campaign, but recheck each reservation:
            # a smaller final synthesis may still fit the unchanged total cap.
            if len(self.batch_costs) >= self.max_calls or sum(self.batch_costs.values()) + tokens > self.max_tokens:
                self.blocked_reason = "本批验收的调用或 Token 上限不足，未发起下一请求。"
                raise BudgetError(self.blocked_reason)
            try:
                request = super().reserve(job, phase, tokens, policy)
            except BudgetError as exc:
                self.blocked_reason = str(exc)
                raise
            self.batch_costs[request] = tokens
            return request

    def settle(self, request_id, usage):
        with self.batch_lock:
            valid = super().settle(request_id, usage)
            with self.connect() as connection:
                cost = connection.execute(
                    "SELECT coalesce(total_tokens,reserved) FROM calls WHERE id=?", (request_id,)
                ).fetchone()[0]
            self.batch_costs[request_id] = cost
            return valid

    def batch_usage(self):
        with self.batch_lock:
            return {
                "requests": len(self.batch_costs),
                "committed_tokens": sum(self.batch_costs.values()),
                "blocked_reason": self.blocked_reason,
            }


class EvaluationUsage(BatchUsageStore):
    def __init__(self, path=None, *, completed_calls=0, completed_tokens=0, **kwargs):
        self.completed_calls = completed_calls
        self.completed_tokens = completed_tokens
        super().__init__(path, **kwargs)

    def reserve(self, job, phase, tokens, policy):
        with self.batch_lock:
            if (
                self.completed_calls + len(self.batch_costs) >= self.max_calls
                or self.completed_tokens + sum(self.batch_costs.values()) + tokens > self.max_tokens
            ):
                self.blocked_reason = "本批含续跑前的用量已达到调用或Token保护上限，未发起请求。"
                raise BudgetError(self.blocked_reason)
            return super().reserve(job, phase, tokens, policy)

    def batch_usage(self):
        value = super().batch_usage()
        value["requests"] += self.completed_calls
        value["committed_tokens"] += self.completed_tokens
        return value

    # A previous cached answer cannot certify the current model. Keep paid usage in
    # the real ledger, but do not read or publish evaluation answers in user cache.
    def cached(self, fingerprint, ttl):
        return None

    def cache_put(self, fingerprint, result):
        pass

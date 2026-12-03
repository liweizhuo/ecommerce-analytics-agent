"""Opt-in real Redis check: public dashboard only, no models or user state writes."""

import json
import sys
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
from dashboard_cache import RedisDashboardCache, cache_key, dashboard_cache, snapshot_version
from studio_backend import _SCOPE_KEYS, _cached_dashboard, dashboard_data, metadata


def main():
    scope = metadata()["scope"]
    config = dict(dashboard_cache().config, namespace="olist:verify:" + uuid.uuid4().hex)
    shared = RedisDashboardCache(config)
    import studio_backend

    original = studio_backend.dashboard_cache
    studio_backend.dashboard_cache = lambda: shared
    key = cache_key("经营总览", tuple(scope[k] for k in _SCOPE_KEYS), snapshot_version(), config["namespace"])
    try:
        _cached_dashboard.cache_clear()
        started = time.perf_counter()
        first = dashboard_data(scope, "经营总览")
        cold_ms = (time.perf_counter() - started) * 1000
        # Simulate another process's empty local LRU, while retaining shared Redis.
        _cached_dashboard.cache_clear()
        started = time.perf_counter()
        second = dashboard_data(scope, "经营总览")
        shared_ms = (time.perf_counter() - started) * 1000
        assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)
        assert shared.stats()["hits"] == 1 and shared.stats()["misses"] == 1
        ttl = shared.connection().ttl(key)
        assert 0 < ttl <= config["ttl_seconds"]
        report = dict(
            passed=True,
            orders=second["summary"]["orders"],
            cold_ms=round(cold_ms, 2),
            shared_hit_ms=round(shared_ms, 2),
            ttl_seconds=ttl,
            stats=shared.stats(),
            external_model_requests=0,
        )
        folder = ROOT / ".cache/redis_cache"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "integration.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(report, ensure_ascii=False))
    finally:
        studio_backend.dashboard_cache = original
        _cached_dashboard.cache_clear()
        shared.connection().delete(key)  # Only our unique verification key, never FLUSHDB.


if __name__ == "__main__":
    main()

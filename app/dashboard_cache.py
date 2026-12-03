"""Optional Redis cache for public dashboard results; never stores conversations or billing.

Process-local LRU remains the first layer. Redis shares computed snapshots across processes.
Failures bypass Redis briefly, so an unavailable cache cannot become a repeated request delay.
"""

import hashlib
import json
import logging
import os
import threading
import time
from functools import lru_cache

from project_paths import DATA_ROOT, ROOT

LOG = logging.getLogger(__name__)


def cache_key(module, scope_values, version, namespace="olist:dashboard:v1"):
    raw = json.dumps([version, module, scope_values], ensure_ascii=False, separators=(",", ":"))
    return namespace + ":" + hashlib.sha256(raw.encode()).hexdigest()


@lru_cache(maxsize=1)
def snapshot_version():
    """Fingerprint once per process, matching the immutable data_tools.source snapshot.

    Data replacement requires a service restart, as before; new code also invalidates old charts.
    Avoid rehashing the large database per request: its size/mtime identify the local snapshot.
    """
    database = DATA_ROOT / "database/olist.duckdb"
    stat = database.stat()
    digest = hashlib.sha256(str((stat.st_size, stat.st_mtime_ns)).encode())
    for file in sorted((ROOT / "app").rglob("*.py")):
        digest.update(str(file.relative_to(ROOT)).encode())
        digest.update(file.read_bytes())
    return digest.hexdigest()


class RedisDashboardCache:
    def __init__(self, config, client=None):
        self.config = config
        self.client = client
        self.disabled_until = 0.0
        self.lock = threading.Lock()
        self.counters = dict(hits=0, misses=0, errors=0, bypasses=0)

    def stats(self):
        with self.lock:
            return dict(self.counters)

    def count(self, name):
        with self.lock:
            self.counters[name] += 1

    def connection(self):
        if self.client is None:
            import redis
            from redis.backoff import NoBackoff
            from redis.retry import Retry

            timeout = self.config["socket_timeout_seconds"]
            self.client = redis.Redis.from_url(
                self.config["url"],
                socket_connect_timeout=timeout,
                socket_timeout=timeout,
                decode_responses=True,
                retry_on_timeout=False,
                retry=Retry(NoBackoff(), 0),
                max_connections=4,
            )
        return self.client

    def unavailable(self):
        self.count("errors")
        self.disabled_until = time.monotonic() + self.config["retry_seconds"]
        LOG.warning("Dashboard Redis unavailable; using local calculation until retry window.")

    def get_or_compute(self, key, build):
        if not self.config.get("enabled") or time.monotonic() < self.disabled_until:
            self.count("bypasses")
            return build()
        try:
            client = self.connection()
            raw = client.get(key)
        except Exception:
            self.unavailable()
            return build()
        if raw is not None:
            try:
                envelope = json.loads(raw)
                if envelope.get("format") == 1 and isinstance(envelope.get("value"), dict):
                    self.count("hits")
                    return envelope["value"]
            except (ValueError, TypeError, AttributeError):
                pass  # A corrupt/old value is a miss, never a business result.
        self.count("misses")
        value = build()  # Business exceptions must remain visible and must not be cached.
        try:
            encoded = json.dumps({"format": 1, "value": value}, ensure_ascii=False, allow_nan=False)
            client.setex(key, self.config["ttl_seconds"], encoded)
        except Exception:
            self.unavailable()
        return value


@lru_cache(maxsize=1)
def dashboard_cache():
    config = json.loads((ROOT / "configs/redis_cache.json").read_text(encoding="utf-8"))
    if "OLIST_REDIS_ENABLED" in os.environ:
        config["enabled"] = os.environ["OLIST_REDIS_ENABLED"].lower() in {"1", "true", "yes"}
    config["url"] = os.environ.get("OLIST_REDIS_URL", config["url"])
    return RedisDashboardCache(config)

"""Redis is optional: validate versioned keys, TTL, corruption and outage fallback offline."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

from dashboard_cache import RedisDashboardCache, cache_key


class FakeRedis:
    def __init__(self):
        self.values = {}
        self.expiry = {}

    def get(self, key):
        return self.values.get(key)

    def setex(self, key, ttl, value):
        self.values[key] = value
        self.expiry[key] = ttl


def cache(client, **options):
    return RedisDashboardCache(dict(enabled=True, ttl_seconds=600, retry_seconds=10, **options), client=client)


def test_shared_hit_and_mutable_result_isolation():
    client = FakeRedis()
    first = cache(client)
    value = first.get_or_compute("key", lambda: {"rows": [1]})
    value["rows"].append(2)
    second = cache(client)
    assert second.get_or_compute("key", lambda: 1 / 0) == {"rows": [1]}
    assert client.expiry["key"] == 600
    assert second.stats()["hits"] == 1


def test_corrupt_cached_value_recomputed():
    client = FakeRedis()
    client.values["key"] = "not json"
    assert cache(client).get_or_compute("key", lambda: {"rows": [2]}) == {"rows": [2]}


def test_outage_falls_back_and_circuit_avoids_repeated_wait():
    class Down:
        calls = 0

        def get(self, key):
            self.calls += 1
            raise ConnectionError("unavailable")

    client = Down()
    shared = cache(client)
    assert shared.get_or_compute("a", lambda: {"value": 1}) == {"value": 1}
    assert shared.get_or_compute("b", lambda: {"value": 2}) == {"value": 2}
    assert client.calls == 1
    assert shared.stats()["errors"] == 1


def test_disabled_never_connects():
    shared = RedisDashboardCache({"enabled": False}, client=object())
    assert shared.get_or_compute("key", lambda: {"value": 1}) == {"value": 1}


def test_version_module_and_every_filter_isolate_keys():
    scope = ("2017-01-01", "2017-12-31", "全部", "全部", 100)
    original = cache_key("经营总览", scope, "data-v1")
    assert original != cache_key("经营总览", scope, "data-v2")
    assert original != cache_key("履约分析", scope, "data-v1")
    for index in range(5):
        changed = list(scope)
        changed[index] = str(changed[index]) + "changed"
        assert original != cache_key("经营总览", tuple(changed), "data-v1")

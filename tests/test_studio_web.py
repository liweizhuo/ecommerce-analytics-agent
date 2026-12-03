import json
import threading
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]


def test_real_http_data_and_conversation_bridge(tmp_path):
    import sys

    sys.path.insert(0, str(ROOT / "app"))
    import studio_server as server
    from conversation_store import ConversationStore
    from data_tools import analyze
    from studio_backend import StudioService

    calls = []

    async def fake_run(question, state):
        calls.append(question)
        data = analyze(state["scope"], "summary")
        result = {
            "question": question,
            "answer": "范围内订单数已查询。[T1]",
            "evidence": {"T1": data},
            "trace": [],
            "tokens": 0,
            "status": "complete",
        }
        return result, state

    service = StudioService(
        store=ConversationStore(tmp_path / "history.sqlite"),
        agent=fake_run,
        usage_reader=lambda: {"used": 0, "limit": 650000, "reserved": 0},
    )
    http = server.create_server(port=0, service=service)
    thread = threading.Thread(target=http.serve_forever, daemon=True)
    thread.start()
    base = "http://127.0.0.1:" + str(http.server_port)
    try:
        metadata = requests.get(base + "/api/meta").json()
        scope = metadata["scope"]
        total_sections = 0
        for module in metadata["modules"]:
            response = requests.get(
                base + "/api/data", params={"scope": json.dumps(scope), "module": module}, timeout=90
            )
            assert response.status_code == 200, response.text
            data = response.json()
            assert data["summary"]["orders"] == 99441
            assert len(data["sections"]) == 4
            assert len(data["overview"]["metrics"]) == 4
            assert data["overview"]["charts"] and data["overview"]["description"]
            total_sections += len(data["sections"])
        assert total_sections == 40
        answer = requests.post(base + "/api/ask", json={"question": "查询订单", "scope": scope}, timeout=60)
        assert answer.status_code == 200, answer.text
        first = answer.json()
        assert len(first["state"]["history"]) == 1
        follow = requests.post(
            base + "/api/ask",
            json={"question": "继续分析", "scope": scope, "thread_id": first["thread_id"]},
            timeout=60,
        ).json()
        assert follow["thread_id"] == first["thread_id"] and len(follow["state"]["history"]) == 2
        assert len(requests.get(base + "/api/threads").json()) == 1
        view = requests.get(base + "/api/evidence", params={"thread": first["thread_id"], "index": 0}).json()
        assert view["T1"]["title"] == "经营概况" and view["T1"]["table"]
        assert calls == ["查询订单", "继续分析"]
    finally:
        http.shutdown()
        http.server_close()

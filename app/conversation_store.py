"""Local conversation UI persistence. No credentials, external writes, or model calls."""

import json
import sqlite3
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class ConversationStore:
    def __init__(self, path=None):
        self.path = Path(path or ROOT / "data/database/ui_conversations.sqlite")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as c:
            c.execute(
                "CREATE TABLE IF NOT EXISTS conversations(id TEXT PRIMARY KEY,title TEXT NOT NULL,state_json TEXT NOT NULL,updated REAL NOT NULL)"
            )

    def connect(self):
        return sqlite3.connect(str(self.path), timeout=10)

    def save(self, thread_id, state):
        if not state.get("history"):
            return thread_id
        thread_id = thread_id or uuid.uuid4().hex
        title = state["history"][0]["question"].strip().replace("\n", " ")[:34]
        value = json.dumps(state, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        with self.connect() as c:
            c.execute(
                "INSERT INTO conversations VALUES(?,?,?,?) ON CONFLICT(id) DO UPDATE SET title=excluded.title,state_json=excluded.state_json,updated=excluded.updated",
                (thread_id, title, value, time.time()),
            )
        return thread_id

    def list(self):
        with self.connect() as c:
            rows = c.execute("SELECT id,title,updated FROM conversations ORDER BY updated DESC LIMIT 30").fetchall()
        return [{"id": r[0], "title": r[1], "updated": r[2]} for r in rows]

    def load(self, thread_id):
        with self.connect() as c:
            r = c.execute("SELECT state_json FROM conversations WHERE id=?", (thread_id,)).fetchone()
        return json.loads(r[0]) if r else None

import json
import sqlite3
import time
from pathlib import Path


class TaskStore:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(str(self.path)) as c:
            c.execute(
                "CREATE TABLE IF NOT EXISTS tasks(id TEXT PRIMARY KEY,payload TEXT NOT NULL,updated REAL NOT NULL)"
            )

    def save(self, result):
        with sqlite3.connect(str(self.path)) as c:
            c.execute(
                "INSERT INTO tasks VALUES(?,?,?) ON CONFLICT(id) DO UPDATE SET payload=excluded.payload,updated=excluded.updated",
                (result["task_id"], json.dumps(result, ensure_ascii=False, allow_nan=False), time.time()),
            )

    def load(self, task_id):
        with sqlite3.connect(str(self.path)) as c:
            r = c.execute("SELECT payload FROM tasks WHERE id=?", (task_id,)).fetchone()
        return json.loads(r[0]) if r else None

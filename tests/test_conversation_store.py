import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
from conversation_store import ConversationStore


def test_save_restore_and_update_without_duplicate_threads(tmp_path):
    s = ConversationStore(tmp_path / "ui.sqlite")
    state = {
        "scope": {"category": "health_beauty"},
        "history": [{"question": "经营为什么变化", "answer": "结果", "evidence": {"T1": {"orders": 5350}}}],
    }
    ident = s.save(None, state)
    assert s.load(ident) == state and len(s.list()) == 1
    state["history"].append({"question": "继续查地区", "answer": "地区结果"})
    assert s.save(ident, state) == ident and len(s.list()) == 1 and len(s.load(ident)["history"]) == 2


def test_empty_conversation_not_saved_and_missing_not_loaded(tmp_path):
    s = ConversationStore(tmp_path / "ui.sqlite")
    assert s.save(None, {"history": []}) is None
    assert s.list() == [] and s.load("missing") is None

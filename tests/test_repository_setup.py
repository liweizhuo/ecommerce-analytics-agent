"""Fresh checkout preparation must never overwrite local keys or authorized budgets."""

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_setup_creates_templates_and_runtime_directories_without_overwrite(tmp_path):
    setup = load_script("setup_local")
    (tmp_path / "configs").mkdir()
    (tmp_path / ".env.example").write_text("LLM_API_KEY=\n", encoding="utf-8")
    (tmp_path / "configs/llm_budget.example.json").write_text('{"enabled":false}', encoding="utf-8")
    setup.initialize(tmp_path)
    assert (tmp_path / "data/database").is_dir()
    assert (tmp_path / "logs").is_dir()
    (tmp_path / ".env").write_text("local key", encoding="utf-8")
    (tmp_path / "configs/llm_budget.json").write_text("local grant", encoding="utf-8")
    setup.initialize(tmp_path)
    assert (tmp_path / ".env").read_text() == "local key"
    assert (tmp_path / "configs/llm_budget.json").read_text() == "local grant"


def test_repository_audit_excludes_private_files_and_detects_credential(tmp_path):
    audit = load_script("check_repository")
    (tmp_path / ".gitignore").write_text(".env\nevaluation/\n", encoding="utf-8")
    (tmp_path / ".env").write_text("sk-" + "A" * 30, encoding="utf-8")
    (tmp_path / "evaluation").mkdir()
    (tmp_path / "evaluation/result.json").write_text("sk-" + "B" * 30, encoding="utf-8")
    (tmp_path / "app").mkdir()
    (tmp_path / "app/sample.py").write_text('key="sk-' + "C" * 30 + '"', encoding="utf-8")
    result = audit.inspect_repository(tmp_path)
    assert not result["passed"]
    assert result["issues"] == [{"path": "app/sample.py", "line": 1, "reason": "credential_pattern"}]
    assert ".env" not in result["files"]
    assert "evaluation/result.json" not in result["files"]

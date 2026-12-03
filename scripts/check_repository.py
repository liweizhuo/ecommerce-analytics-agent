"""Local pre-publication audit. Does not initialize, stage, commit or push this project.

Uses a disposable Git directory to interpret the actual .gitignore without touching the project.
Reports candidate paths and redacted issue locations, never credential contents. Pattern scanning
is a useful check, not a guarantee that all private information has been discovered.
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP_TREES = {".git", ".venv", "node_modules", "__pycache__", ".cache", ".pytest_cache", ".ruff_cache"}
CREDENTIAL = re.compile(r"sk-[A-Za-z0-9_-]{20,}|AKIA[A-Z0-9]{16}|-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----")
LOCAL_PATH = re.compile(r"(?<![\w])[A-Za-z]:[\\/]")
TEXT_EXTENSIONS = {
    ".py",
    ".ps1",
    ".js",
    ".mjs",
    ".html",
    ".css",
    ".json",
    ".yaml",
    ".yml",
    ".toml",
    ".md",
    ".txt",
    ".sql",
}


def candidate_files(root):
    paths = []
    for directory, children, files in os.walk(root):
        children[:] = sorted(name for name in children if name not in SKIP_TREES)
        for name in sorted(files):
            path = Path(directory) / name
            paths.append(path.relative_to(root).as_posix())
    git = shutil.which("git")
    if not git:
        raise RuntimeError("Git is required to verify repository ignore rules.")
    with tempfile.TemporaryDirectory(prefix="olist-repository-check-") as folder:
        subprocess.run([git, "init", "--quiet", folder], check=True, capture_output=True)
        shutil.copyfile(root / ".gitignore", Path(folder) / ".gitignore")
        result = subprocess.run(
            [git, "-c", "core.quotepath=false", "check-ignore", "--no-index", "-z", "--stdin"],
            cwd=folder,
            input=("\0".join(paths) + "\0").encode(),
            capture_output=True,
        )
        if result.returncode not in (0, 1):
            raise RuntimeError("Git ignore evaluation failed.")
        ignored = set(result.stdout.decode("utf-8").strip("\0").split("\0"))
    return sorted(path for path in paths if path not in ignored)


def inspect_repository(root=ROOT):
    root = Path(root).resolve()
    files = candidate_files(root)
    issues, local_paths = [], []
    for relative in files:
        path = root / relative
        if path.stat().st_size > 5 * 1024 * 1024:
            issues.append({"path": relative, "line": None, "reason": "large_file"})
            continue
        if path.suffix not in TEXT_EXTENSIONS and path.name != ".env.example":
            continue
        for number, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            if CREDENTIAL.search(line):
                issues.append({"path": relative, "line": number, "reason": "credential_pattern"})
            if path.suffix in {".py", ".ps1"} and LOCAL_PATH.search(line):
                local_paths.append({"path": relative, "line": number})
    return {
        "passed": not issues,
        "files": files,
        "candidate_count": len(files),
        "issues": issues,
        "absolute_source_paths": local_paths,
        "note": "Local pattern audit only; review the candidate file list before publication.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / ".cache/repository_review/candidates.json")
    args = parser.parse_args()
    result = inspect_repository()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "files"}, ensure_ascii=False))
    raise SystemExit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()

"""Prepare an empty checkout; never overwrite existing secrets, budgets or data."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNTIME_DIRECTORIES = (
    "data/raw",
    "data/processed",
    "data/database",
    "data/indexes",
    "logs",
    "outputs",
    "evaluation",
    ".cache",
)
TEMPLATES = ((".env.example", ".env"), ("configs/llm_budget.example.json", "configs/llm_budget.json"))


def initialize(root=ROOT):
    root = Path(root)
    for directory in RUNTIME_DIRECTORIES:
        (root / directory).mkdir(parents=True, exist_ok=True)
    created = []
    for source, target in TEMPLATES:
        destination = root / target
        if destination.exists():
            continue
        content = (root / source).read_bytes()
        try:
            with destination.open("xb") as output:
                output.write(content)
        except FileExistsError:
            continue  # Another setup process won the race; its configuration must be preserved.
        created.append(target)
    return {"created": created, "existing_configs_preserved": True}


def main():
    print(json.dumps(initialize(), ensure_ascii=False))


if __name__ == "__main__":
    main()

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class AgentDefinition:
    name: str
    description: str
    tools: tuple
    max_steps: int
    prompt: str

    @classmethod
    def load(cls, path):
        text = Path(path).read_text(encoding="utf-8")
        parts = text.split("---", 2)
        if len(parts) != 3 or parts[0].strip():
            raise ValueError("Agent定义需要frontmatter。")
        cfg = json.loads(parts[1])
        required = {"name", "description", "tools", "max_steps"}
        if set(cfg) != required:
            raise ValueError("Agent配置缺字段或包含未知字段。")
        if not isinstance(cfg["tools"], list) or not cfg["tools"] or any(not isinstance(t, str) for t in cfg["tools"]):
            raise ValueError("工具清单无效。")
        if type(cfg["max_steps"]) is not int or cfg["max_steps"] <= 0:
            raise ValueError("步骤数无效。")
        if not all(isinstance(cfg[k], str) and cfg[k].strip() for k in ["name", "description"]) or not parts[2].strip():
            raise ValueError("缺少Agent描述或Prompt。")
        return cls(cfg["name"], cfg["description"], tuple(cfg["tools"]), cfg["max_steps"], parts[2].strip())

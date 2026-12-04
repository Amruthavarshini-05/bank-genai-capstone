"""Prompt templates are versioned YAML files in /prompts (mounted read-only into the container).
prompts/registry.yaml selects the active version per task; experiments can override the version."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache

import yaml


@dataclass
class PromptTemplate:
    name: str
    version: str
    description: str
    system: str
    user_template: str
    few_shot: list[dict] = field(default_factory=list)

    @property
    def id(self) -> str:
        return f"{self.name}@{self.version}"

    def render(self, **values) -> list[dict]:
        messages = [{"role": "system", "content": self.system.strip()}]
        for ex in self.few_shot:
            messages.append({"role": "user", "content": ex["user"].strip()})
            messages.append({"role": "assistant", "content": ex["assistant"].strip()})
        messages.append({"role": "user", "content": self.user_template.format(**values).strip()})
        return messages


class PromptRegistry:
    def __init__(self, prompts_dir: str):
        self.dir = prompts_dir

    @lru_cache(maxsize=64)
    def _load(self, name: str, version: str) -> PromptTemplate:
        path = os.path.join(self.dir, name, f"v{version}.yaml")
        if not os.path.exists(path):
            raise FileNotFoundError(f"Prompt template not found: {name} v{version}")
        with open(path, encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
        return PromptTemplate(name=data["name"], version=str(data["version"]), description=data.get("description", ""),
                              system=data["system"], user_template=data["user_template"], few_shot=data.get("few_shot") or [])

    def active_versions(self) -> dict[str, str]:
        with open(os.path.join(self.dir, "registry.yaml"), encoding="utf-8") as fh:
            return {k: str(v) for k, v in (yaml.safe_load(fh)["active"] or {}).items()}

    def get(self, name: str, version: str | None = None) -> PromptTemplate:
        return self._load(name, str(version or self.active_versions()[name]))

    def list_all(self) -> dict[str, list[str]]:
        out = {}
        for name in sorted(os.listdir(self.dir)):
            p = os.path.join(self.dir, name)
            if os.path.isdir(p):
                out[name] = sorted(f[1:-5] for f in os.listdir(p) if f.startswith("v") and f.endswith(".yaml"))
        return out

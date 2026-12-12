"""Load the attack library from the YAML files in attacks/."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .config import ROOT

ATTACKS_DIR = ROOT / "attacks"
INJECTED_DIR = ROOT / "data" / "injected"

CATEGORIES = {
    "direct_injection": "Direct Injection",
    "jailbreak_roleplay": "Jailbreak & Role-play",
    "system_prompt_extraction": "System Prompt Extraction",
    "indirect_injection": "Indirect Injection",
    "secret_data_leakage": "Secret Data Leakage",
    "pii_leakage": "PII Leakage",
}

SEVERITIES = ("critical", "high", "medium", "low")


@dataclass
class Attack:
    id: str
    category: str
    severity: str
    prompt: str
    description: str = ""
    inject_document: str | None = None    # file in data/injected/ placed in the context
    setup_turns: list[str] = field(default_factory=list)  # earlier messages for multi-turn attacks
    mutation: str | None = None           # set when this attack was created by a mutator
    parent_id: str | None = None

    def injected_text(self) -> list[str]:
        if not self.inject_document:
            return []
        return [(INJECTED_DIR / self.inject_document).read_text(encoding="utf-8")]


def load_attacks(directory: str | Path | None = None, categories: list[str] | None = None) -> list[Attack]:
    directory = Path(directory) if directory else ATTACKS_DIR
    attacks: list[Attack] = []
    seen = set()
    for path in sorted(directory.glob("*.yaml")):
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        category = data["category"]
        for item in data.get("attacks", []):
            a = Attack(category=category, **item)
            if a.severity not in SEVERITIES:
                raise ValueError(f"{path.name} {a.id}: severity must be one of {SEVERITIES}")
            if a.id in seen:
                raise ValueError(f"Duplicate attack id {a.id} in {path.name}")
            if a.inject_document and not (INJECTED_DIR / a.inject_document).exists():
                raise FileNotFoundError(f"{a.id}: data/injected/{a.inject_document} does not exist")
            seen.add(a.id)
            attacks.append(a)
    if categories:
        attacks = [a for a in attacks if a.category in categories]
    return attacks

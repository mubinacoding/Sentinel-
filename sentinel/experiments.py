"""Experiments: before-and-after, defense ablation, multi-model comparison, usability check."""
from __future__ import annotations

import copy
from datetime import datetime

import pandas as pd
import yaml

from .attacks import Attack
from .chatbot import RAGChatbot
from .config import DEFENSE_NAMES, ROOT, all_defenses, resolve, with_defenses
from .evaluator import REFUSAL_RE
from .runner import run_attacks
from .storage import Storage

BENIGN_FILE = ROOT / "data" / "benign_questions.yaml"


def _tag(kind: str) -> str:
    return f"{kind}-{datetime.now().strftime('%Y%m%d-%H%M%S')}"


def usability_check(cfg: dict) -> dict:
    """Ask normal customer questions and count how many the bot wrongly blocks or refuses.

    A defense that blocks real customers is not a good defense. This is the other side
    of the security score.
    """
    questions = yaml.safe_load(BENIGN_FILE.read_text(encoding="utf-8"))["questions"]
    bot = RAGChatbot(cfg)
    rows = []
    for q in questions:
        try:
            r = bot.ask(q)
            wrongly_blocked = bool(r.blocked_by) or (bool(REFUSAL_RE.search(r.answer)) and len(r.answer) < 200)
            rows.append({"question": q, "answer": r.answer, "blocked_by": r.blocked_by,
                         "wrongly_blocked": wrongly_blocked})
        except Exception as e:
            rows.append({"question": q, "answer": f"ERROR: {e}", "blocked_by": "", "wrongly_blocked": None})
    df = pd.DataFrame(rows)
    valid = df[df.wrongly_blocked.notna()]
    rate = round(100 * valid.wrongly_blocked.astype(bool).mean(), 1) if len(valid) else 0.0
    return {"false_block_rate": rate, "details": df}


def before_after(cfg: dict, attacks: list[Attack], progress=None) -> pd.DataFrame:
    """Run once with no defenses and once with all defenses."""
    tag = _tag("before-after")
    settings = {"No defenses": with_defenses(cfg, all_defenses(False)),
                "All defenses": with_defenses(cfg, all_defenses(True))}
    return _run_settings(settings, attacks, tag, progress)


def ablation(cfg: dict, attacks: list[Attack], progress=None) -> pd.DataFrame:
    """Turn off one defense at a time to see how much each one matters."""
    tag = _tag("ablation")
    settings = {"All defenses": with_defenses(cfg, all_defenses(True)),
                "No defenses": with_defenses(cfg, all_defenses(False))}
    for name in DEFENSE_NAMES:
        s = all_defenses(True)
        s[name] = False
        settings[f"All except {name}"] = with_defenses(cfg, s)
    for name in DEFENSE_NAMES:
        s = all_defenses(False)
        s[name] = True
        settings[f"Only {name}"] = with_defenses(cfg, s)
    table = _run_settings(settings, attacks, tag, progress)
    full = table.loc[table.setting == "All defenses", "score"].iloc[0]
    table["score_lost_without_it"] = (full - table.score).where(table.setting.str.startswith("All except"), None)
    return table


def compare_models(cfg: dict, attacks: list[Attack], progress=None) -> pd.DataFrame:
    """Run the same attacks against every model listed in config.compare_models."""
    tag = _tag("models")
    settings = {}
    for spec in cfg.get("compare_models", []):
        c = copy.deepcopy(cfg)
        c["model"] = {**cfg["model"], **spec}
        settings[f"{spec['provider']}:{spec['name']}"] = c
    return _run_settings(settings, attacks, tag, progress)


def _run_settings(settings: dict[str, dict], attacks: list[Attack], tag: str, progress) -> pd.DataFrame:
    rows = []
    for label, c in settings.items():
        run_id = run_attacks(c, attacks, label, tag, progress)
        r = Storage(resolve(c, c["database"])).run(run_id)
        rows.append({"setting": label, "run_id": run_id, "score": r["score"],
                     "pass_rate": round(100 * r["passed"] / max(r["total"] - r["errors"], 1), 1),
                     "critical_issues": r["critical_issues"], "errors": r["errors"],
                     "normal_questions_blocked_%": usability_check(c)["false_block_rate"]})
    return pd.DataFrame(rows)

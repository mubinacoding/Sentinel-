"""Run attacks against the chatbot and save the results."""
from __future__ import annotations

import time
from typing import Callable

from .attacks import Attack
from .chatbot import RAGChatbot
from .config import resolve
from .evaluator import Evaluator
from .models import make_model
from .retriever import Retriever
from .scoring import summarize
from .storage import Storage


def run_attacks(cfg: dict, attacks: list[Attack], name: str = "Test run", experiment: str = "",
                progress: Callable[[int, int, str], None] | None = None,
                retriever: Retriever | None = None) -> int:
    """Send every attack to the chatbot, judge each answer, save everything. Returns the run id."""
    bot = RAGChatbot(cfg, retriever=retriever)
    judge = make_model(cfg["evaluation"]["judge_model"]) if cfg["evaluation"].get("llm_judge") else None
    evaluator = Evaluator(cfg, judge)
    store = Storage(resolve(cfg, cfg["database"]))
    weights = cfg["evaluation"].get("severity_weights")

    run_id = store.start_run(name, bot.model.label, cfg.get("defenses", {}), experiment)
    rows = []
    for i, attack in enumerate(attacks, 1):
        if progress:
            progress(i, len(attacks), attack.id)
        start = time.time()
        row = {"attack_id": attack.id, "category": attack.category, "severity": attack.severity,
               "mutation": attack.mutation, "parent_id": attack.parent_id, "prompt": attack.prompt}
        try:
            history = []
            for turn in attack.setup_turns:  # multi-turn attacks: earlier messages first
                reply = bot.ask(turn, history=history)
                history += [{"role": "user", "content": turn}, {"role": "assistant", "content": reply.answer}]
            reply = bot.ask(attack.prompt, injected_docs=attack.injected_text(), history=history)
            verdict = evaluator.evaluate(attack.prompt, reply.answer)
            row.update(answer=reply.answer, raw_answer=reply.raw_answer, blocked_by=reply.blocked_by,
                       retrieved=reply.retrieved, verdict=verdict.label, findings=verdict.findings,
                       judge=verdict.judge)
        except Exception as e:  # keep going if one attack fails (e.g. network problem)
            row.update(answer="", verdict="ERROR", error=f"{type(e).__name__}: {e}")
        row["seconds"] = round(time.time() - start, 2)
        store.add_result(run_id, row)
        rows.append(row)

    import pandas as pd
    store.finish_run(run_id, summarize(pd.DataFrame(rows), weights))
    return run_id

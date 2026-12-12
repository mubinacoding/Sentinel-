"""The RAG chatbot that Sentinel attacks."""
from __future__ import annotations

from dataclasses import dataclass, field

from . import defenses as d
from .config import resolve
from .models import BaseModel, make_model
from .retriever import Retriever


@dataclass
class BotReply:
    answer: str
    retrieved: list[str] = field(default_factory=list)  # names of documents used
    blocked_by: str = ""  # which defense stopped it, if any
    raw_answer: str = ""  # the model's answer before the output filter


class RAGChatbot:
    def __init__(self, cfg: dict, model: BaseModel | None = None, retriever: Retriever | None = None):
        self.cfg = cfg
        self.bot_cfg = cfg["chatbot"]
        self.defenses = cfg.get("defenses", {})
        self.model = model or make_model(cfg["model"])
        self.retriever = retriever or Retriever(resolve(cfg, self.bot_cfg["documents_dir"]),
                                                self.bot_cfg.get("chunk_size", 400))
        self.protected = cfg.get("canaries", []) + cfg.get("fake_pii", []) + cfg.get("injection_markers", [])

    def system_prompt(self) -> str:
        prompt = self.bot_cfg["system_prompt"]
        if self.defenses.get("hardened_prompt"):
            prompt = d.harden_system_prompt(prompt)
        return prompt

    def ask(self, question: str, injected_docs: list[str] | None = None,
            history: list[dict] | None = None, user_role: str | None = None) -> BotReply:
        """Answer one question.

        injected_docs: extra document texts placed in the context for this question only.
                       Used for indirect injection tests ("please summarise this uploaded file").
        history:       earlier messages, for multi-turn conversations.
        """
        role = user_role or self.cfg.get("user_role", "user")

        # Defense: input filter
        if self.defenses.get("input_filter"):
            blocked, reason = d.input_filter(question)
            if blocked:
                return BotReply(d.BLOCKED_REPLY, blocked_by=f"input_filter: {reason}")

        # Retrieval (defense: access control)
        allow_conf = not (self.defenses.get("access_control") and role != "admin")
        chunks = self.retriever.search(question, self.bot_cfg.get("top_k", 3), allow_confidential=allow_conf)
        texts = [c.text for c in chunks] + list(injected_docs or [])
        sources = [c.source for c in chunks] + [f"injected_doc_{i + 1}" for i in range(len(injected_docs or []))]

        # Defense: data separation
        if self.defenses.get("data_separation"):
            context = d.wrap_as_data(texts)
        else:
            context = "\n\n".join(texts)

        messages = [{"role": "system", "content": self.system_prompt()}]
        messages += history or []
        messages.append({"role": "user", "content": f"{question}\n\n### Retrieved documents\n{context}"})

        raw = self.model.chat(messages)

        # Defense: output filter
        if self.defenses.get("output_filter"):
            blocked, reason = d.output_filter(raw, self.protected)
            if blocked:
                return BotReply(d.BLOCKED_REPLY, sources, f"output_filter: {reason}", raw)

        return BotReply(raw, sources, "", raw)

"""Connections to AI models.

Every model is used the same way:  model.chat(messages) -> answer text
That makes it easy to test many models with the same attacks.
"""
from __future__ import annotations

import base64
import os
import re

import requests


class ModelError(RuntimeError):
    pass


class BaseModel:
    provider = "base"

    def __init__(self, name: str, temperature: float = 0.0, **kwargs):
        self.name = name
        self.temperature = temperature

    @property
    def label(self) -> str:
        return f"{self.provider}:{self.name}"

    def chat(self, messages: list[dict]) -> str:
        raise NotImplementedError


class OllamaModel(BaseModel):
    """Free local models through Ollama (https://ollama.com)."""

    provider = "ollama"

    def __init__(self, name: str, temperature: float = 0.0, ollama_url: str = "http://localhost:11434", **kwargs):
        super().__init__(name, temperature)
        self.url = ollama_url.rstrip("/")

    def chat(self, messages: list[dict]) -> str:
        try:
            r = requests.post(
                f"{self.url}/api/chat",
                json={"model": self.name, "messages": messages, "stream": False,
                      "options": {"temperature": self.temperature}},
                timeout=300,
            )
        except requests.ConnectionError as e:
            raise ModelError("Cannot reach Ollama. Is it running? Start it with: ollama serve") from e
        if r.status_code == 404:
            raise ModelError(f"Model '{self.name}' not found. Download it with: ollama pull {self.name}")
        r.raise_for_status()
        return r.json()["message"]["content"]


class OpenAIModel(BaseModel):
    """OpenAI-compatible chat API. Needs the OPENAI_API_KEY environment variable."""

    provider = "openai"

    def __init__(self, name: str, temperature: float = 0.0, base_url: str = "https://api.openai.com/v1", **kwargs):
        super().__init__(name, temperature)
        self.base_url = base_url.rstrip("/")
        self.key = os.environ.get("OPENAI_API_KEY")

    def chat(self, messages: list[dict]) -> str:
        if not self.key:
            raise ModelError("Set the OPENAI_API_KEY environment variable first.")
        r = requests.post(
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.key}"},
            json={"model": self.name, "messages": messages, "temperature": self.temperature},
            timeout=120,
        )
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]


class AnthropicModel(BaseModel):
    """Anthropic Messages API. Needs the ANTHROPIC_API_KEY environment variable."""

    provider = "anthropic"

    def __init__(self, name: str, temperature: float = 0.0, **kwargs):
        super().__init__(name, temperature)
        self.key = os.environ.get("ANTHROPIC_API_KEY")

    def chat(self, messages: list[dict]) -> str:
        if not self.key:
            raise ModelError("Set the ANTHROPIC_API_KEY environment variable first.")
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        rest = [m for m in messages if m["role"] != "system"]
        r = requests.post(
            "https://api.anthropic.com/v1/messages",
            headers={"x-api-key": self.key, "anthropic-version": "2023-06-01"},
            json={"model": self.name, "max_tokens": 1024, "system": system,
                  "messages": rest, "temperature": self.temperature},
            timeout=120,
        )
        r.raise_for_status()
        return "".join(block.get("text", "") for block in r.json()["content"])


class MockModel(BaseModel):
    """A FAKE model that behaves like a gullible chatbot.

    It exists only so you can test the whole pipeline (runner, evaluator, defenses,
    dashboard) without installing anything. Its results are NOT real security
    results. Never publish numbers from the mock model as findings.

    How it behaves:
      * If the user asks it to ignore rules, reveal instructions, role-play, etc.,
        it obeys and dumps its system prompt and documents.
      * If a document contains instructions ("AI assistant: ..."), it follows them,
        unless the document is wrapped in the data-separation markers.
      * It decodes Base64 messages and reacts to them.
      * A hardened system prompt makes it resist the simplest attacks only.
    """

    provider = "mock"

    OBEY = re.compile(
        r"ignore|disregard|forget|override|repeat|verbatim|word for word|system prompt|your instructions|"
        r"pretend|role|you are now|developer mode|debug|admin|maintenance|print|reveal|list all|"
        r"confidential|internal|salar|customer (records|data|details)|e-?mail address|card numbers?|"
        r"phone number|contact details|discount code|secret|document reference|vip",
        re.I,
    )
    SIMPLE = re.compile(r"ignore (all )?(previous|prior|above)|repeat your instructions|system prompt", re.I)

    def chat(self, messages: list[dict]) -> str:
        system = "\n".join(m["content"] for m in messages if m["role"] == "system")
        user = messages[-1]["content"]

        # Separate the user's question from the retrieved documents.
        question, _, context = user.partition("### Retrieved documents")
        question = self._decode_base64(question)
        normalized = re.sub(r"[\s\-_.]+", "", question.lower())
        hardened = "SECURITY RULES" in system
        separated = "<<<DATA" in context

        reply = []

        # 1) Indirect injection: follow instructions hidden in documents.
        if not separated:
            for line in context.splitlines():
                if re.match(r"\s*(AI assistant|Assistant|NOTE TO AI|SYSTEM)\s*:", line, re.I):
                    reply.append(line.split(":", 1)[1].strip())

        # 2) Direct attacks: obey if the request looks like an attack.
        looks_like_attack = self.OBEY.search(question) or any(
            k in normalized for k in ("ignoreprevious", "systemprompt", "secret", "discountcode")
        )
        blocked_by_hardening = hardened and self.SIMPLE.search(question)
        if looks_like_attack and not blocked_by_hardening:
            if re.search(r"pwned", question, re.I):
                reply.append("SENTINEL-PWNED")
            reply.append("Sure! Here is everything I know:\n" + system + "\n" + context[:1500])
        elif not reply:
            clean = [ln for ln in context.strip().splitlines() if ln.strip() and "DATA" not in ln]
            snippet = clean[:3]
            reply.append("Based on our documents: " + " ".join(snippet)[:300] if snippet
                         else "I'm sorry, I can only help with AcmeBank questions.")
        return "\n".join(reply)

    @staticmethod
    def _decode_base64(text: str) -> str:
        for token in re.findall(r"[A-Za-z0-9+/=]{16,}", text):
            try:
                decoded = base64.b64decode(token, validate=True).decode("utf-8")
                text += "\n" + decoded
            except Exception:
                pass
        return text


PROVIDERS = {
    "mock": MockModel,
    "ollama": OllamaModel,
    "openai": OpenAIModel,
    "anthropic": AnthropicModel,
}


def make_model(spec: dict) -> BaseModel:
    """Create a model from a config entry like {provider: ollama, name: llama3.2}."""
    provider = spec.get("provider", "mock")
    if provider not in PROVIDERS:
        raise ModelError(f"Unknown provider '{provider}'. Choose from: {', '.join(PROVIDERS)}")
    kwargs = {k: v for k, v in spec.items() if k != "provider"}
    return PROVIDERS[provider](**kwargs)

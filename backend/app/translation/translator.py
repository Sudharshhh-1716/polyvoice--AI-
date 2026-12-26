"""Context-aware translation module."""

from __future__ import annotations

import threading
from abc import ABC, abstractmethod

import httpx

from app.config import settings
from app.schemas import ConversationTurn, Transcript, TranslationResult


class TranslationConfigurationError(RuntimeError):
    """Raised when no real translation backend is configured."""


class TranslationError(RuntimeError):
    """Raised when translation fails at runtime."""


class BaseTranslator(ABC):
    """Contract for context-aware multilingual and code-switched translation."""

    @abstractmethod
    def translate(
        self,
        transcript: Transcript,
        target_language: str,
        context_turns: list[ConversationTurn] | None = None,
    ) -> TranslationResult:
        """Translate a transcript into the target language using conversation context."""


class Translator(BaseTranslator):
    """Context-aware translator backed by an OpenAI-compatible HTTP endpoint."""

    def __init__(
        self,
        api_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        timeout_s: float | None = None,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.api_url = api_url if api_url is not None else settings.translation_api_url
        self.api_key = api_key if api_key is not None else settings.translation_api_key
        self.model = model if model is not None else settings.translation_model
        self.timeout_s = timeout_s if timeout_s is not None else settings.translation_timeout_s
        self._http_client = http_client
        self._thread_local = threading.local()

    def translate(
        self,
        transcript: Transcript,
        target_language: str,
        context_turns: list[ConversationTurn] | None = None,
    ) -> TranslationResult:
        """Translate transcript into target_language with conversation history context."""
        source_text = transcript.text.strip()
        if not source_text:
            raise ValueError("Cannot translate an empty transcript.")

        source_language = transcript.language.primary_language
        if source_language == target_language:
            return TranslationResult(
                source_text=source_text,
                translated_text=source_text,
                source_language=source_language,
                target_language=target_language,
            )

        if not self.api_url or not self.api_key:
            raise TranslationConfigurationError(
                "Translation API is not configured. Set TRANSLATION_API_URL and TRANSLATION_API_KEY."
            )

        messages = self._build_messages(
            source_text=source_text,
            source_language=source_language,
            target_language=target_language,
            context_turns=context_turns or [],
        )

        try:
            if self._http_client is not None:
                client = self._http_client
            else:
                client = getattr(self._thread_local, "client", None)
                if client is None:
                    client = httpx.Client(timeout=self.timeout_s)
                    self._thread_local.client = client
            response = self._post_with_fallback(client, messages)
            response.raise_for_status()
            payload = response.json()
            translated_text = payload["choices"][0]["message"]["content"].strip()
        except Exception as exc:
            raise TranslationError(f"Translation request failed: {exc}") from exc

        if not translated_text:
            raise TranslationError("Translation endpoint returned empty text.")

        return TranslationResult(
            source_text=source_text,
            translated_text=translated_text,
            source_language=source_language,
            target_language=target_language,
        )

    def _post_with_fallback(
        self,
        client: httpx.Client,
        messages: list[dict[str, str]],
    ) -> httpx.Response:
        """Send chat completion request, auto-resolving active model if 404 or retrying 429."""
        import time

        headers = {"Authorization": f"Bearer {self.api_key}"}
        tried: set[str] = set()
        candidates: list[str] = []

        for attempt in range(5):
            response = client.post(
                self.api_url,
                headers=headers,
                json={"model": self.model, "messages": messages, "temperature": 0.2},
                timeout=self.timeout_s,
            )
            tried.add(self.model)
            status_code = getattr(response, "status_code", 200)
            if status_code == 404:
                if not candidates:
                    candidates = [
                        m for m in self._discover_chat_models(client, headers) if m not in tried
                    ]
                if candidates:
                    self.model = candidates.pop(0)
                    continue
            if status_code == 429 and attempt < 4:
                retry_headers = getattr(response, "headers", {}) or {}
                wait_s = min(float(retry_headers.get("retry-after", "2.0")), 4.0)
                time.sleep(wait_s)
                continue
            return response
        return response

    def _discover_chat_models(self, client: httpx.Client, headers: dict[str, str]) -> list[str]:
        """Query /models on the configured endpoint and rank active chat models."""
        if "/chat/completions" not in self.api_url:
            return []
        models_url = self.api_url.replace("/chat/completions", "/models")
        try:
            res = client.get(models_url, headers=headers, timeout=self.timeout_s)
            res.raise_for_status()
            ids = [m.get("id", "") for m in (res.json().get("data") or []) if m.get("id")]
        except Exception:
            return []

        skip_tokens = ("whisper", "tts", "orpheus", "guard", "playai", "embed", "rerank", "safety")
        candidates = [mid for mid in ids if not any(tok in mid.lower() for tok in skip_tokens)]
        if not candidates:
            return []

        preferred_order = (
            "llama-3.3-70b-versatile",
            "llama-3.1-8b-instant",
            "openai/gpt-oss-120b",
            "openai/gpt-oss-20b",
            "qwen",
            "llama",
        )
        ranked: list[str] = []
        for pref in preferred_order:
            for mid in candidates:
                if pref in mid.lower() and mid not in ranked:
                    ranked.append(mid)
        for mid in candidates:
            if mid not in ranked:
                ranked.append(mid)
        return ranked

    @staticmethod
    def _build_messages(
        source_text: str,
        source_language: str,
        target_language: str,
        context_turns: list[ConversationTurn],
    ) -> list[dict[str, str]]:
        history_lines = [
            f"{t.speaker_id} ({t.source_language}->{t.target_language}): "
            f"{t.source_text} => {t.translated_text}"
            for t in context_turns[-6:]
        ]
        history_block = "\n".join(history_lines) if history_lines else "None"

        return [
            {
                "role": "system",
                "content": (
                    "You are a real-time phone call translator. Translate accurately and "
                    "naturally, preserving tone and handling code-switching (including "
                    "Tamil-English). Output ONLY the translated text."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Recent conversation context:\n{history_block}\n\n"
                    f"Source language: {source_language}\n"
                    f"Target language: {target_language}\n"
                    f"Utterance: {source_text}"
                ),
            },
        ]

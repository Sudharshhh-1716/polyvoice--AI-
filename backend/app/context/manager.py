"""Conversation context and dynamic participant language state management."""

from __future__ import annotations

import threading
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass, field

from app.schemas import ConversationTurn


class BaseContextManager(ABC):
    """Contract for tracking conversation history and per-speaker language state."""

    @abstractmethod
    def update_speaker_language(self, session_id: str, speaker_id: str, language: str) -> None:
        """Record the latest detected language for a participant (supports dynamic switching)."""

    @abstractmethod
    def get_target_language(self, session_id: str, speaker_id: str) -> str | None:
        """Return the inferred understood language for the other participant, if known."""

    @abstractmethod
    def add_turn(self, session_id: str, turn: ConversationTurn) -> None:
        """Append a translated turn to the session history."""

    @abstractmethod
    def get_recent_turns(self, session_id: str, limit: int = 10) -> list[ConversationTurn]:
        """Retrieve recent turns for context-aware translation."""


@dataclass
class _SessionState:
    speaker_languages: dict[str, str] = field(default_factory=dict)
    turns: deque[ConversationTurn] = field(default_factory=lambda: deque(maxlen=50))


class ConversationContextManager(BaseContextManager):
    """Thread-safe in-memory conversation state and dynamic language tracker."""

    def __init__(self, max_turns: int = 50) -> None:
        self._max_turns = max_turns
        self._sessions: dict[str, _SessionState] = {}
        self._lock = threading.Lock()

    def _get_or_create_session(self, session_id: str) -> _SessionState:
        state = self._sessions.get(session_id)
        if state is None:
            state = _SessionState(turns=deque(maxlen=self._max_turns))
            self._sessions[session_id] = state
        return state

    def update_speaker_language(self, session_id: str, speaker_id: str, language: str) -> None:
        """Record or update a speaker's active language for dynamic switching."""
        with self._lock:
            state = self._get_or_create_session(session_id)
            state.speaker_languages[speaker_id] = language

    def get_target_language(self, session_id: str, speaker_id: str) -> str | None:
        """Infer the peer's understood language from other active speakers in the session."""
        with self._lock:
            state = self._sessions.get(session_id)
            if state is None:
                return None
            for other_speaker, lang in state.speaker_languages.items():
                if other_speaker != speaker_id:
                    return lang
            return None

    def add_turn(self, session_id: str, turn: ConversationTurn) -> None:
        """Append a completed turn to the bounded session history."""
        with self._lock:
            state = self._get_or_create_session(session_id)
            state.turns.append(turn)

    def get_recent_turns(self, session_id: str, limit: int = 10) -> list[ConversationTurn]:
        """Return up to `limit` most recent conversation turns in chronological order."""
        if limit <= 0:
            return []
        with self._lock:
            state = self._sessions.get(session_id)
            if state is None:
                return []
            turns = list(state.turns)
            return turns[-limit:]

    def clear_session(self, session_id: str) -> None:
        """Remove all state for a finished call session."""
        with self._lock:
            self._sessions.pop(session_id, None)

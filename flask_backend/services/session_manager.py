"""
In-memory game session manager.

Each game session holds a GamePipeline instance and associated metadata.
Sessions are identified by a UUID and stored in a thread-safe dict.
"""

from __future__ import annotations

import json
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional


class GameSession:
    """Wraps a GamePipeline instance with session metadata."""

    def __init__(self, session_id: str, pipeline: Any) -> None:
        self.session_id = session_id
        self.pipeline = pipeline
        self.created_at = datetime.now(timezone.utc).isoformat()
        self.turn_number = 0
        self.player_names: list[str] = []
        self.player_roles: list[dict] = []
        self.lock = threading.Lock()
        # When validate_action returns "roll required", store pending roll for perform_roll
        self.pending_roll: Optional[Dict[str, Any]] = None  # player_index, roll_decision (dict), effective_action, was_modified

    def to_summary(self) -> Dict[str, Any]:
        return {
            "session_id": self.session_id,
            "created_at": self.created_at,
            "turn_number": self.turn_number,
            "player_names": self.player_names,
            "current_node": self.pipeline.current_node_id,
            "num_investigators": len(self.pipeline.investigators),
        }


class SessionManager:
    """Thread-safe store of active game sessions."""

    def __init__(self, persist_dir: Optional[str] = None) -> None:
        self._sessions: Dict[str, GameSession] = {}
        self._lock = threading.Lock()
        self._persist_dir = Path(persist_dir) if persist_dir else None
        if self._persist_dir:
            self._persist_dir.mkdir(parents=True, exist_ok=True)

    def create_session(self, pipeline: Any) -> GameSession:
        session_id = uuid.uuid4().hex[:12]
        session = GameSession(session_id=session_id, pipeline=pipeline)
        with self._lock:
            self._sessions[session_id] = session
        return session

    def get_session(self, session_id: str) -> Optional[GameSession]:
        with self._lock:
            return self._sessions.get(session_id)

    def delete_session(self, session_id: str) -> bool:
        with self._lock:
            return self._sessions.pop(session_id, None) is not None

    def list_sessions(self) -> list[Dict[str, Any]]:
        with self._lock:
            return [s.to_summary() for s in self._sessions.values()]

    def persist_session(self, session_id: str) -> Optional[str]:
        """Save a session's game state to disk."""
        session = self.get_session(session_id)
        if not session or not self._persist_dir:
            return None
        path = self._persist_dir / f"{session_id}.json"
        state = session.pipeline.get_game_state_json()
        state["session_meta"] = session.to_summary()
        path.write_text(json.dumps(state, indent=2), encoding="utf-8")
        return str(path)

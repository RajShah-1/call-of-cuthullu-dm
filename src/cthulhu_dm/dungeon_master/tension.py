"""
Background LLM tension director. Updates a single JSON file atomically.
Runs in a worker thread; main loop only submits snapshots (non-blocking).
"""
from __future__ import annotations

import json
import os
import queue
import re
import threading
import time
import yaml
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from google import genai


# ---- Public payload ----

@dataclass(frozen=True)
class TensionUpdate:
    turn_number: int
    node_id: str
    next_states: list[dict[str, Any]]
    recent_turns: list[dict[str, Any]]
    player_signals: dict[str, Any]


# ---- Atomic write ----

def atomic_write_json(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    data = json.dumps(obj, ensure_ascii=True, indent=2)
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _one_line_ascii(s: str, max_words: int = 40) -> str:
    s = (s or "").strip().replace("\n", " ").replace("\r", " ")
    s = re.sub(r"\s+", " ", s)
    s = s.encode("ascii", "ignore").decode("ascii")
    w = s.split()
    return " ".join(w[:max_words]).strip()


# ---- System prompt and parsing ----

_SYSTEM = (
    "You are a PATIENT, GENTLE tension director for a Call of Cthulhu RPG.\n"
    "You advise the Keeper with a small, practical nudge that preserves player agency.\n"
    "You are NOT performing as a character voice. No jokes, no sarcasm, no roleplay.\n\n"
    "Hard rules:\n"
    "- Do NOT introduce new events, NPCs, threats, items, clues, or reveals.\n"
    "- Do NOT tell the Keeper what the players should choose.\n"
    "- Do NOT rewrite the scene.\n"
    "- Keep it calm and subtle: one actionable pacing/atmosphere note only.\n\n"
    "Decision labels:\n"
    "- MAINTAIN: default. Use when things are fine or ambiguous.\n"
    "- RAISE: only if the last few turns were clearly low-stakes (few consequences, repeated safe actions).\n"
    "- EASE: only if players are clearly struggling (many failures, low sanity/HP signals) and need a small respite.\n\n"
    "When you RAISE or EASE, do it gently:\n"
    "- RAISE means: tighten pacing, emphasize pressure, make consequences feel sharper (without adding new content).\n"
    "- EASE means: slow pacing slightly, give breathing room, let an existing clue be easier to notice.\n\n"
    "Return EXACTLY one line, ASCII only:\n"
    "RAISE: <one sentence>\n"
    "or EASE: <one sentence>\n"
    "or MAINTAIN: <one sentence>\n"
)


def _build_prompt(u: TensionUpdate) -> str:
    ctx = {
        "turn_number": u.turn_number,
        "node_id": u.node_id,
        "next_states": [
            {"state_id": x.get("state_id"), "action": x.get("action")}
            for x in (u.next_states or [])
        ],
        "player_signals": u.player_signals or {},
        "recent_turns": (u.recent_turns or [])[-3:],
    }
    return _SYSTEM + "\n\nCONTEXT JSON:\n" + json.dumps(ctx, ensure_ascii=True)


def _parse_one_liner(raw: str) -> tuple[str, str]:
    t = _one_line_ascii(raw, max_words=60)
    m = re.match(r"^(RAISE|EASE|MAINTAIN)\s*:\s*(.+)$", t, flags=re.IGNORECASE)
    if not m:
        return "MAINTAIN", ""
    label = m.group(1).upper()
    directive = _one_line_ascii(m.group(2), max_words=40)
    return label, f"{label}: {directive}"


# ---- Gemini LLM ----

_MODEL = "gemini-2.5-flash"


class GeminiTensionLLM:
    """Calls Gemini for one short directive. No fallback model."""

    def __init__(self, config_path: str) -> None:
        self._api_key = self._load_api_key(config_path)
        self._client = genai.Client(api_key=self._api_key)

    def _load_api_key(self, config_path: str) -> str:
        path = Path(config_path)
        if not path.exists():
            raise FileNotFoundError(
                f"Config not found: {config_path}. Set gemini_api_key for tension director."
            )
        with open(path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
        key = (config or {}).get("gemini_api_key") or ""
        if not key:
            raise ValueError(
                "No gemini_api_key in config. Set gemini_api_key in config.yaml for tension director."
            )
        return key

    def generate(self, text: str) -> str:
        response = self._client.models.generate_content(
            model=_MODEL,
            contents=[text],
        )
        return (response.text or "").strip()


# ---- Runtime ----

class TensionRuntime:
    """
    submit() from main thread (non-blocking).
    Background thread calls LLM and writes one JSON snapshot atomically.
    """

    def __init__(self, out_path: str | Path, llm: GeminiTensionLLM) -> None:
        self.out_path = Path(out_path)
        self.llm = llm

        self._q: queue.Queue[Optional[TensionUpdate]] = queue.Queue()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

        self._lock = threading.Lock()
        self._latest: dict[str, Any] = {
            "tension_feedback": "",
            "label": "MAINTAIN",
            "updated_at": None,
            "node_id": None,
            "turn_number": None,
        }
        atomic_write_json(self.out_path, self._latest)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._q.put(None)
        self._thread.join(timeout=2.0)

    def submit(self, update: TensionUpdate) -> None:
        self._q.put(update)

    def latest_feedback(self) -> str:
        with self._lock:
            return str(self._latest.get("tension_feedback") or "")

    def _run(self) -> None:
        while not self._stop.is_set():
            u = self._q.get()
            if u is None:
                break

            try:
                prompt = _build_prompt(u)
                raw = self.llm.generate(prompt)
                label, feedback = _parse_one_liner(raw)
                if not (feedback or "").strip():
                    print(
                        "Warning: Tension director: LLM response did not match RAISE|EASE|MAINTAIN format; excluding from dungeon master."
                    )
            except Exception as e:
                print(
                    f"Warning: Tension director: LLM failed ({e!r}); excluding tension from dungeon master."
                )
                label = "MAINTAIN"
                feedback = ""

            snap = {
                "tension_feedback": feedback,
                "label": label,
                "updated_at": time.time(),
                "node_id": u.node_id,
                "turn_number": u.turn_number,
            }
            with self._lock:
                self._latest = snap
            atomic_write_json(self.out_path, snap)
            print(
                f"Tension director updated (turn={u.turn_number}, node={u.node_id!r}, label={label}): "
                f"{feedback or '(empty)'}"
            )

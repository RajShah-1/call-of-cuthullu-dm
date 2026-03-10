# Call of Cthulhu: The Unseen Narrator — Backend

**Speak your move. The story answers back.**

A great Dungeon Master (DM) does far more than narrate. They listen closely, enforce rules fairly, pace tension, protect player agency, and keep the world coherent even when players do the unexpected. **Call of Cthulhu: The Unseen Narrator** is a layered game-mastering system that combines narrative generation with strict control logic, state tracking, rules grounding, combat resolution, and voice interaction. This repository contains the **DM engine**, **Flask API**, and all backend services that the UI talks to.

---

## Why We Built This

Tabletop communities care deeply about immersion, fairness, and continuity. Most AI storytelling demos can generate prose but break the game loop: impossible actions pass, outcomes are declared without risk, and narrative jumps ignore scene progression. We wanted a system that behaves like a Keeper:

- **Validate** what players attempt  
- **Decide** when dice are actually needed  
- **Resolve** uncertainty with consequences  
- **Move** the story through a structured state graph  
- **Deliver** the experience through voice, narration, music, and scene handouts  

---

## What This Repo Contains

- **Meta controller** — Safety and feasibility checks before narrative generation  
- **Roll intelligence** — When to roll, which skill/stat, deny actions that need skills the character doesn’t have  
- **State–action graph** — World states and validated transitions (including two-hop validation and terminal states)  
- **Dungeon Master engine** — Structured JSON output per player (narrative, suggested actions, clues, HP/sanity deltas, music/handout recommendations)  
- **Combat mode** — Dedicated resolver with round-by-round state, roll checks, and damage  
- **Voice & TTS** — Deepgram (and optional edge-tts) for streaming TTS; narration and cached narrative audio  
- **Flask API** — Session setup, validation, rolls, submit-turn, state, transition, TTS, media and image serving  
- **Session persistence** — Game state and session manager for multi-session use  

---

## Features

| Area | Features |
|------|----------|
| **Safety** | Reject impossible actions, hijacking, and declared outcomes; rewrite “I succeed” into attempt-based actions |
| **Rolls** | Conservative rule: roll only when outcome is uncertain and meaningful; skill/characteristic from investigator data |
| **State** | Explicit world states and transitions; validated reachability and terminal states |
| **DM output** | Per-player narrative, suggested actions, clues, NPCs, HP/sanity deltas, music and handout cues |
| **Combat** | Round tracking, action validation, roll-based damage, handoff to narrative |
| **Media** | Ambient music and clue/handout images served from DM data; TTS stream and cache |
| **API** | REST endpoints for setup, validate-action, check-roll, perform-roll, submit-turn, state, transition, TTS, media |

---

## Installation

### Prerequisites

- **Python 3.10+**
- **Poetry** (recommended) or pip with a venv  
- Optional: **Conda** (e.g. `conda activate hacklytics`) if you use it for the interpreter

### Steps

1. **Clone the repo** and go to the backend root:

   ```bash
   cd call-of-cuthullu-dm
   ```

2. **Use a virtual environment** (recommended):

   ```bash
   # Option A: Poetry (creates/uses its own venv)
   poetry install

   # Option B: Use conda as the interpreter and install deps with Poetry
   conda activate hacklytics
   poetry config virtualenvs.create false
   poetry install
   ```

3. **Configure API keys and settings**:

   Copy or create a `config.yaml` in the repo root (same folder as `pyproject.toml`). The Flask app and DM pipeline read from this file. **Do not commit real keys.**

   ```yaml
   # config.yaml (use your own keys)
   openrouter_api_key: YOUR_OPENROUTER_API_KEY
   openrouter_model: arcee-ai/trinity-large-preview:free
   DEEPGRAM_API_KEY: YOUR_DEEPGRAM_API_KEY

   # Optional: Actian VectorAI DB
   actian:
     enabled: false
     host: localhost
     port: 50051

   media:
     auto_open_assets: false
   ```

   - **OPENROUTER_API_KEY** — Used for DM, safety, roll-check, combat, tension, and graph generation LLM calls.  
   - **openrouter_model** — Model ID to run through OpenRouter (default: `arcee-ai/trinity-large-preview:free`).  
   - **DEEPGRAM_API_KEY** — Required for TTS (narration and cached narrative audio). Without it, TTS endpoints will skip generation or fail.

   You can also set `SECRET_KEY` via the `SECRET_KEY` environment variable for Flask.

4. **Run the Flask backend**:

   From the repo root, run the Flask app (which lives in `flask_backend/`):

   ```bash
   cd flask_backend
   python run.py
   ```

   Or from the repo root with the module path:

   ```bash
   python -m flask_backend.run
   ```

   The server listens on **http://0.0.0.0:5050** by default. The UI must point to this URL (e.g. `VITE_API_BASE=http://127.0.0.1:5050` in the frontend).

---

## API Overview

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | Health check |
| GET | `/api/setup/roles` | Available character roles and opening scene |
| GET | `/api/setup/occupations` | Available occupations |
| POST | `/api/setup/init` | Create a new game session |
| POST | `/api/setup/players` | Assign player names and roles |
| GET | `/api/game/state/<session_id>` | Current game state |
| GET | `/api/game/graph/<session_id>` | State–action graph for the session |
| POST | `/api/game/validate-action` | Validate a player action (allowed / modified / rejected / roll_required) |
| POST | `/api/game/check-roll` | Check if a roll is required for the action |
| POST | `/api/game/perform-roll` | Perform the pending roll |
| POST | `/api/game/submit-turn` | Submit turn with actions (and optional roll info) |
| POST | `/api/game/transition` | Transition to a target state node |
| GET | `/api/game/sessions` | List sessions |
| POST | `/api/game/tts` | Stream TTS for given text |
| GET | `/api/game/tts/cached/<cache_id>` | Fetch cached TTS by ID |
| GET | `/media/<path:filename>` | Ambient music files |
| GET | `/images/<path:filename>` | Clue/handout images |

---

## Project Layout

```
call-of-cuthullu-dm/
├── config.yaml              # API keys and options (do not commit secrets)
├── pyproject.toml
├── src/
│   └── cthulhu_dm/          # DM engine
│       ├── metacontroller/  # Safety, roll check, roll resolution, state space, combat
│       ├── dungeon_master/ # DM pipeline, validator, tension, RAG
│       ├── narration/       # TTS backends (Deepgram, edge-tts)
│       ├── voice_input/     # Voice input (e.g. Deepgram listener)
│       ├── toolkit/         # Character state, etc.
│       └── data/            # opening_scene.json, state_action_graph.json, images, ambient_music
├── flask_backend/
│   ├── app.py               # Flask app factory
│   ├── config.py            # Flask and paths config
│   ├── run.py               # Run server (port 5050)
│   ├── routes/              # health, setup, game, media
│   └── services/            # game_service, session_manager
└── tests/
```

---

## Meta Controller (Game Logic Guardrails)

The meta-controller runs **before** narrative generation:

- **Safety module** — Rejects physically impossible human actions, blocks game-hijacking or declared outcomes, and rewrites guaranteed-success phrasing into attempt-based actions. Uses scene and DM context to judge feasibility.

Usage from Python:

```python
from cthulhu_dm.metacontroller import MetaController, SafetyModule, SafetyResult

controller = MetaController()
result = controller.check_player_input("I fly to the lighthouse")
assert not result.allowed
assert "cannot fly" in (result.reason or "").lower()

result = controller.check_player_input("I walk to the lighthouse")
assert result.allowed
```

---

## Running With the UI

1. Create and configure `config.yaml` (see above).  
2. Start this backend: `cd flask_backend && python run.py` (listens on port **5050**).  
3. In the **cathulu_ui** repo, set `VITE_API_BASE=http://127.0.0.1:5050` and run `npm run dev`.  
4. Open the UI (e.g. http://localhost:5173) and run a session (campaign → players → game).

---

## Built With

- **Python 3.10+**, **Poetry**
- **Flask**, **flask-cors**
- **langchain-openai**, **langchain-core**, **openrouter**
- **Deepgram**, **edge-tts**
- **PyYAML**, **NetworkX**, **PyPDF2**

---

*Built for **Hacklytics 2026: Golden Byte**. The Unseen Narrator is a game-mastering system: it enforces mechanics, keeps persistent state, uses fail-forward dice outcomes, and integrates voice and media — not a generic AI chat.*

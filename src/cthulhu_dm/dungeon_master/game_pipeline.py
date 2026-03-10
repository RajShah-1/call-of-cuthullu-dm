"""
Integrated game pipeline: character_state + state_action_graph + safety + RAG dungeon master
+ voice input (Deepgram STT) + narration (TTS).

Pipeline flow:
1. Load investigators from initial_character_states.json
2. Load state-action graph from state_action_graph.json (or create from input.pdf)
3. Track game state: current node, tension, mood, visited nodes
4. On each turn: collect player actions (voice or text) -> safety check -> roll check -> DM -> narrate
5. Optionally apply state transitions based on player choices
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Any

_src_dir = Path(__file__).resolve().parent.parent.parent
if str(_src_dir) not in sys.path:
    sys.path.insert(0, str(_src_dir))

from cthulhu_dm.toolkit.character_state import InvestigatorFactory, investigator_to_dict
from cthulhu_dm.metacontroller.combat import CombatEngine, CombatRuntimeState
from cthulhu_dm.metacontroller.roll import perform_roll, RollResult
from cthulhu_dm.metacontroller.roll_check import RollDecision, RollModule
from cthulhu_dm.metacontroller import ControllerContext, MetaController, SafetyError, SafetyModule
from cthulhu_dm.dungeon_master.dungeon_master import DungeonMaster
from cthulhu_dm.dungeon_master import validator as dm_validator
from cthulhu_dm.dungeon_master.tension import OpenRouterTensionLLM, TensionRuntime, TensionUpdate
from cthulhu_dm.voice_input import collect_single_player_action
from cthulhu_dm.narration import speak_dm_output

try:
    from cthulhu_dm.data.scripts.create_state_action_graph import (
        create_state_action_graph,
    )
except ImportError:
    create_state_action_graph = None


# Default paths (relative to package data)
_DM_DIR = Path(__file__).resolve().parent
_DATA_DIR = _DM_DIR.parent / "data"
_PROJECT_ROOT = _DM_DIR.parent.parent.parent
DEFAULT_CONFIG = str(_PROJECT_ROOT / "config.yaml")
DEFAULT_PDF = str(_DATA_DIR / "Input.txt")
DEFAULT_GRAPH_JSON = str(_DATA_DIR / "state_action_graph.json")
DEFAULT_CHARACTERS = str(_DATA_DIR / "initial_character_states.json")

# When True, skip interactive prompts and assign fixed test players: Trisha=1, Raj=2, Khooshrin=3, Tejas=4
IS_TEST = True


class GamePipeline:
    """
    Orchestrates the full game pipeline: characters, state-action graph, and dungeon master.
    """

    def __init__(
        self,
        config_path: str = DEFAULT_CONFIG,
        pdf_path: str = DEFAULT_PDF,
        graph_path: str = DEFAULT_GRAPH_JSON,
        character_path: Optional[str] = None,
        base_dir: Optional[Path] = None,
        tension_enabled: bool = False,
    ):
        """
        Initialize the pipeline.

        Args:
            config_path: Path to config.yaml (OpenRouter API key/model)
            pdf_path: Path to rulebook source file (Input.txt or input.pdf)
            graph_path: Path to state_action_graph.json
            character_path: Override for initial_character_states.json (uses InvestigatorFactory default if None)
            base_dir: Base directory for relative paths (default: src/)
            tension_enabled: If False, tension director is disabled (no background LLM, no directive to DM).
        """
        self.base_dir = Path(base_dir) if base_dir else Path(__file__).parent
        self.tension_enabled = tension_enabled
        self.config_path = str(Path(config_path) if Path(config_path).is_absolute() else self.base_dir / config_path)
        self.pdf_path = str(Path(pdf_path) if Path(pdf_path).is_absolute() else self.base_dir / pdf_path)
        self.graph_path = str(Path(graph_path) if Path(graph_path).is_absolute() else self.base_dir / graph_path)

        # Override InvestigatorFactory path if provided
        if character_path:
            InvestigatorFactory.DATA_FILE = str(self.base_dir / character_path)

        self.graph: Dict[str, Any] = {"nodes": [], "edges": []}
        self.node_by_id: Dict[str, Dict] = {}
        self.edges_from: Dict[str, List[Dict]] = {}

        self.current_node_id: Optional[str] = None
        self.visited_nodes: List[str] = []
        self.current_tension: str = "medium"
        self.current_mood: str = "mysterious"
        # Optional custom scene description set during interactive setup
        self.custom_scene_text: Optional[str] = None

        self.investigators: List[Any] = []
        self.dungeon_master: Optional[DungeonMaster] = None
        self.meta_controller: Optional[MetaController] = None
        self.combat_engine: Optional[CombatEngine] = None
        self.combat_state: CombatRuntimeState = CombatRuntimeState()
        self.pending_combat_summary: Optional[str] = None
        
        # Game state tracking: maintains a sequential list of game state nodes
        self.game_state_nodes: List[Dict[str, Any]] = []
        self.game_state_node_counter: int = 0  # Increments to create unique node IDs

        self._load_graph()
        self._load_investigators()
        self._init_dungeon_master()
        self._init_meta_controller()
        self._init_combat_engine()
        self._init_tension_runtime()

    def _load_graph(self) -> None:
        """Load state-action graph from JSON."""
        path = Path(self.graph_path)
        if not path.exists():
            raise FileNotFoundError(
                f"State-action graph not found: {self.graph_path}. "
                "Run create_state_action_graph first or provide a valid graph JSON."
            )
        with open(path, "r", encoding="utf-8") as f:
            self.graph = json.load(f)

        self.node_by_id = {n["id"]: n for n in self.graph.get("nodes", [])}
        self.edges_from = {}
        for e in self.graph.get("edges", []):
            src = e.get("source")
            if src not in self.edges_from:
                self.edges_from[src] = []
            self.edges_from[src].append(e)

        # Default to first non-terminal node if not set
        if not self.current_node_id and self.node_by_id:
            for nid, n in self.node_by_id.items():
                if not n.get("is_terminal", False):
                    self.current_node_id = nid
                    break
            if not self.current_node_id:
                self.current_node_id = list(self.node_by_id.keys())[0]
        
        # Initialize visited_nodes with the starting state
        if self.current_node_id and not self.visited_nodes:
            self.visited_nodes.append(self.current_node_id)

    def _is_terminal_node(self, node_id: Optional[str]) -> bool:
        if not node_id:
            return False
        node = self.node_by_id.get(node_id) or {}
        return bool(node.get("is_terminal", False))

    def _terminal_targets_from_current(self) -> List[str]:
        if not self.current_node_id:
            return []
        terminals: List[str] = []
        for edge in self.edges_from.get(self.current_node_id, []):
            target = edge.get("target")
            if self._is_terminal_node(target):
                terminals.append(target)
        return terminals

    def _terminal_from_combat_end_reason(self, end_reason: str) -> Optional[str]:
        reason = (end_reason or "").strip().lower()
        terminals_from_here = self._terminal_targets_from_current()

        if reason == "players_defeated":
            return "terminal_death" if "terminal_death" in self.node_by_id else None
        if reason == "players_fled":
            if "terminal_escaped_boat" in terminals_from_here:
                return "terminal_escaped_boat"
            return None
        if reason == "enemies_defeated":
            if "terminal_survived_night" in terminals_from_here:
                return "terminal_survived_night"
            return None
        if reason == "narrative_exit":
            return terminals_from_here[0] if len(terminals_from_here) == 1 else None
        return None

    def _attach_game_over_metadata(
        self,
        output: Dict[str, Any],
        reason: str = "terminal_state_reached",
    ) -> Dict[str, Any]:
        if not isinstance(output, dict):
            output = {}
        output["game_over"] = True
        output["end_state"] = self.current_node_id
        output["end_reason"] = reason
        gsu = output.get("game_state_update")
        if not isinstance(gsu, dict):
            gsu = {}
            output["game_state_update"] = gsu
        gsu["suggested_next_state"] = self.current_node_id
        return output

    def _load_investigators(self) -> None:
        """Load investigators from initial_character_states.json."""
        self.investigators = InvestigatorFactory.get_all()

    def _init_dungeon_master(self) -> None:
        """Initialize RAG-based dungeon master."""
        self.dungeon_master = DungeonMaster(
            config_path=self.config_path,
            pdf_path=self.pdf_path,
        )

    def _init_meta_controller(self) -> None:
        """Initialize meta controller (safety module) for action validation."""
        self.meta_controller = MetaController(config_path=self.config_path)
        self.safety_module = SafetyModule(config_path=self.config_path)
        self.roll_module = RollModule(
            config_path=self.config_path,
            state_action_graph=self.graph,
        )

    def _init_combat_engine(self) -> None:
        """Initialize combat mode engine (OpenRouter + roll checks)."""
        self.combat_engine = CombatEngine(
            config_path=self.config_path,
            state_action_graph=self.graph,
        )

    def _init_tension_runtime(self) -> None:
        """Initialize background tension director (non-blocking LLM updates one JSON file). Disabled if tension_enabled is False."""
        if not self.tension_enabled:
            self.tension_runtime = None
            return
        tension_path = Path(__file__).resolve().parent / "tension.json"
        llm = OpenRouterTensionLLM(config_path=self.config_path)
        self.tension_runtime = TensionRuntime(str(tension_path), llm)
        self.tension_runtime.start()

    def _submit_tension_update(
        self,
        roll_information_per_player: Optional[List[Optional[Dict[str, Any]]]] = None,
    ) -> None:
        """Submit a tension snapshot to the background worker (non-blocking). No-op if tension disabled."""
        if not self.tension_enabled or self.tension_runtime is None:
            return
        roll_information_per_player = roll_information_per_player or []
        failures = 0
        for ri in roll_information_per_player:
            if not ri or not isinstance(ri, dict):
                continue
            if ri.get("counts_as_failure") or ri.get("success") is False:
                failures += 1
        sanity_low = False
        for inv in self.investigators:
            try:
                s = int(inv.get_sanity() if hasattr(inv, "get_sanity") else getattr(inv, "sanity", 99))
                if s <= 30:
                    sanity_low = True
                    break
            except (TypeError, ValueError):
                pass
        next_states = [
            {"state_id": e.get("target"), "action": e.get("action", "")}
            for e in self.edges_from.get(self.current_node_id or "", [])
        ]
        recent = self.game_state_nodes[-3:]
        recent_turns = []
        for n in recent:
            player_nodes = {
                p.get("name"): p.get("state_action_graph_node") or p.get("player_location")
                for p in (n.get("players") or [])
            }
            recent_turns.append({
                "turn_number": n.get("turn_number"),
                "player_nodes": player_nodes,
            })
        update = TensionUpdate(
            turn_number=len(self.game_state_nodes),
            node_id=self.current_node_id or "",
            next_states=next_states,
            recent_turns=recent_turns,
            player_signals={"failures": failures, "sanity_low": sanity_low},
        )
        self.tension_runtime.submit(update)

    def _extract_combat_setup(self, dm_output: Dict[str, Any]) -> tuple[bool, int, str]:
        if not isinstance(dm_output, dict):
            return False, 0, ""
        start = bool(dm_output.get("start_combat_scenario", False))
        setup = dm_output.get("combat_setup") or {}
        try:
            count = int(setup.get("enemy_count", 1) or 1)
        except Exception:
            count = 1
        reason = str(setup.get("reason", "") or "")
        return start, max(1, count), reason

    def _apply_combat_player_changes(self, per_player: list[dict[str, Any]]) -> None:
        for item in per_player:
            pname = item.get("player_name")
            if not pname:
                continue
            inv = next((x for x in self.investigators if x.get_name() == pname), None)
            if not inv:
                continue

            hp_change = int(item.get("hp_change", 0) or 0)
            sanity_change = int(item.get("sanity_change", 0) or 0)

            # HP: clamp between 0 and 15 (reasonable max for Call of Cthulhu)
            try:
                cur_hp = int(inv.get_hit_points())
            except Exception:
                cur_hp = 0
            max_hp = 15  # Conservative max for CoC investigator
            new_hp = max(0, min(cur_hp + hp_change, max_hp))
            inv.set_hit_points(str(new_hp))

            # Sanity: clamp between 0 and 99 (Call of Cthulhu standard)
            try:
                cur_sanity = int(inv.get_sanity())
            except Exception:
                cur_sanity = 50
            new_sanity = max(0, min(cur_sanity + sanity_change, 99))
            inv.set_sanity(str(new_sanity))

    def _run_combat_round(self, actions_per_player: List[str]) -> Dict[str, Any]:
        # Validate combat state
        if not self.combat_state.active:
            return {
                "scenarios": [],
                "combat_error": "Combat is not active.",
                "game_state_update": {"suggested_next_state": self.current_node_id},
                "combat_over": True,
            }
        
        if not self.combat_engine:
            return {
                "scenarios": [],
                "combat_error": "Combat engine is not initialized.",
                "game_state_update": {"suggested_next_state": self.current_node_id},
                "combat_over": True,
            }

        # Check max rounds to prevent infinite loops
        MAX_COMBAT_ROUNDS = 20
        if self.combat_state.round_number >= MAX_COMBAT_ROUNDS:
            self.combat_state.active = False
            return {
                "scenarios": [
                    {
                        "player_name": inv.get_name(),
                        "narrative": "Combat has reached a stalemate. Both sides withdraw.",
                        "suggested_actions": ["regroup"],
                        "relevant_clues": [],
                        "relevant_npcs": [],
                        "environmental_elements": [],
                        "graph_connection": "stalemate_exit",
                        "tension_impact": "medium",
                        "mood_shift": "tense calm",
                        "hp_change": 0,
                        "sanity_loss": False,
                        "sanity_loss_amount": None,
                    }
                    for inv in self.investigators
                ],
                "game_state_update": {
                    "suggested_next_state": self.current_node_id,
                    "tension_change": "-1",
                    "mood_change": "wary",
                    "ambient_music": "none",
                    "handout_image": "none",
                },
                "combat_mode": False,
                "combat_over": True,
                "combat_resolution": {
                    "end_reason": "stalemate",
                    "round_summary": f"Combat reached stalemate after {self.combat_state.round_number} rounds.",
                },
            }

        players = [investigator_to_dict(inv) for inv in self.investigators]
        result = self.combat_engine.resolve_round(
            self.combat_state,
            players=players,
            player_actions=actions_per_player,
            current_node_id=self.current_node_id,
            state_action_graph=self.graph,
        )

        per_player = result.get("per_player") if isinstance(result, dict) else None
        if isinstance(per_player, list):
            self._apply_combat_player_changes(per_player)

        # Check for auto-victory: all enemies dead
        if self.combat_state.enemy.total_hp <= 0:
            result["combat_over"] = True
            result["end_reason"] = "enemies_defeated"

        # Check for auto-defeat: all players incapacitated
        all_incapacitated = all(
            int(inv.get_hit_points() or 0) == 0 
            for inv in self.investigators
        )
        if all_incapacitated:
            result["combat_over"] = True
            result["end_reason"] = "players_defeated"

        combat_over = bool(result.get("combat_over", False)) if isinstance(result, dict) else False
        if combat_over:
            self.combat_state.active = False
            self.pending_combat_summary = str(result.get("round_summary", "Combat ended.") or "Combat ended.")

        scenarios = []
        if isinstance(per_player, list):
            for item in per_player:
                scenarios.append(
                    {
                        "player_name": item.get("player_name"),
                        "narrative": item.get("narrative", ""),
                        "narrative_drive": item.get("suggested_action", ""),
                        "suggested_actions": [item.get("suggested_action", "hold position")],
                        "relevant_clues": [],
                        "relevant_npcs": ["younglings"],
                        "environmental_elements": ["combat chaos"],
                        "graph_connection": "Combat mode active",
                        "tension_impact": "high",
                        "mood_shift": "violent and urgent",
                        "hp_change": item.get("hp_change", 0),
                        "sanity_loss": (item.get("sanity_change", 0) or 0) < 0,
                        "sanity_loss_amount": abs(int(item.get("sanity_change", 0) or 0)),
                    }
                )

        return {
            "scenarios": scenarios,
            "game_state_update": {
                "suggested_next_state": self.current_node_id,
                "tension_change": "+1" if not combat_over else "0",
                "mood_change": "combat" if not combat_over else "post-combat",
                "ambient_music": "younglings_fight_flight.mp3" if not combat_over else "none",
                "handout_image": "art_youngling_creature.png" if not combat_over else "none",
            },
            "combat_mode": True,
            "combat_over": combat_over,
            "combat_resolution": result,
        }

    def _build_controller_context(self, player_dict: Dict[str, Any]) -> ControllerContext:
        """Build ControllerContext for safety check from a single player's data."""
        character_state = dict(player_dict)
        character_state["location"] = self.current_node_id
        last_dm_output = None
        if self.game_state_nodes and isinstance(self.game_state_nodes[-1], dict):
            last_dm_output = self.game_state_nodes[-1].get("dm_output")
        return ControllerContext(
            character_state=character_state,
            state_action_graph=self.graph,
            tension_level=0.5,
            custom_scene_text=self.custom_scene_text or "",
            last_dm_output=last_dm_output,
        )

    def _safety_check_action(
        self, user_action: str, player_dict: Dict[str, Any], previous_game_states: Optional[List[Dict[str, Any]]] = None
    ) -> tuple[bool, Optional[str]]:
        """
        Run safety check on player action. Returns (allowed, final_action).
        final_action is the action to use (original or modified); None if rejected.
        Passes game history to the LLM for logical consistency checking.
        """
        if not user_action or not (user_action or "").strip():
            return False, None
        try:
            context = self._build_controller_context(player_dict)
            result = self.meta_controller.check_player_input(user_action.strip(), context=context, game_history=previous_game_states)
            if result.verdict.value == "REJECTED":
                return False, None
            # ALLOWED or MODIFIED
            final = result.final_input if result.final_input else user_action.strip()
            return True, final
        except SafetyError:
            return False, None

    def get_voice_action_for_player(
        self,
        player_name: str,
        inv: Any,
    ) -> str:
        """
        Collect one player's action via voice input with safety + roll check retry loop.

        Prompts the player via STT, runs the safety module, then the roll module.
        On rejection or denial the player is re-prompted until a valid action is accepted.
        Falls back to text input if voice capture returns nothing repeatedly.

        Returns the accepted (safe, roll-allowed) action string.
        """
        base_player = investigator_to_dict(inv, roll_information=None)
        context = self._build_controller_context(base_player)
        retry = False

        while True:
            transcript = collect_single_player_action(
                player_name,
                display_name=player_name,
                retry_prompt=retry,
            ).strip()

            if not transcript:
                print(f"{player_name}, please say what you want to do.")
                retry = True
                continue

            # Safety check
            try:
                safety_result = self.safety_module.check(transcript, context=context)
            except SafetyError as exc:
                print(f"Safety check failed: {exc}. Try again.")
                retry = True
                continue

            if not safety_result.allowed:
                reason = safety_result.reason or "That action is not allowed."
                print(f"{player_name}: {reason}")
                retry = True
                continue

            safe_action = safety_result.final_input or transcript

            # Roll check
            try:
                roll_decision = self.roll_module.decide(safe_action, context=context)
                print("Roll decision: ", roll_decision)
            except Exception as exc:
                print(f"Roll check failed: {exc}. Try again.")
                retry = True
                continue

            if roll_decision.action_denied:
                reason = roll_decision.deny_reason or "That action is denied."
                print(f"{player_name}: {reason}")
                retry = True
                continue

            return roll_decision, safe_action

    def narrate(self, dm_output: Dict[str, Any], **tts_kwargs) -> None:
        """Speak the DM output narrative via TTS (Edge TTS or Deepgram)."""
        if "scenarios" in dm_output:
            speak_dm_output(dm_output, **tts_kwargs)
        else:
            print("(No 'scenarios' in DM output; skipping narration.)")

    def ensure_graph_exists(self) -> None:
        """Create state-action graph from PDF if it does not exist."""
        path = Path(self.graph_path)
        if path.exists():
            return
        if create_state_action_graph is None:
            raise ImportError(
                "create_state_action_graph not available. "
                "Install dependencies and ensure cthulhu_dm.data.scripts is importable."
            )
        create_state_action_graph(
            pdf_path=self.pdf_path,
            yaml_config=self.config_path,
            output_json=self.graph_path,
        )
        self._load_graph()

    def set_state(self, node_id: str) -> None:
        """Set current state by node id and track in visited nodes."""
        if node_id not in self.node_by_id:
            raise ValueError(f"Unknown node id: {node_id}")
        
        # Only update if the state actually changed
        if self.current_node_id != node_id:
            self.current_node_id = node_id
            if node_id not in self.visited_nodes:
                self.visited_nodes.append(node_id)
        elif not self.visited_nodes:
            # If this is the initial state and visited_nodes is empty, add it
            if node_id not in self.visited_nodes:
                self.visited_nodes.append(node_id)

    def get_next_states(self) -> List[Dict[str, Any]]:
        """Get possible next states (edges) from current node."""
        if not self.current_node_id:
            return []
        edges = self.edges_from.get(self.current_node_id, [])
        return [
            {
                "state_id": e.get("target"),
                "action": e.get("action", ""),
                "conditions": e.get("conditions", ""),
                "probabilistic": e.get("probabilistic", False),
            }
            for e in edges
        ]
    
    def get_player_next_states(self, player_location: str) -> List[Dict[str, Any]]:
        """Get possible next states (edges) from a specific player's current location."""
        if not player_location:
            return []
        edges = self.edges_from.get(player_location, [])
        return [
            {
                "state_id": e.get("state_id") or e.get("target"),
                "action": e.get("action", ""),
                "conditions": e.get("conditions", ""),
                "probabilistic": e.get("probabilistic", False),
            }
            for e in edges
        ]

    def get_current_state_dict(self) -> Dict[str, Any]:
        """Build current_state dict for dungeon master from graph node."""
        if not self.current_node_id:
            return {}
        node = self.node_by_id.get(self.current_node_id, {})
        return {
            "location": self.current_node_id,
            "world_state": node.get("world_state", ""),
            "scene_description": self.custom_scene_text or node.get("world_state", ""),
            "player_location": node.get("player_location", ""),
            "available_clues": node.get("available_clues", []),
            "possible_next_events": node.get("possible_events", []),
            "next_states": self.get_next_states(),
        }

    def build_game_data(
        self,
        actions_per_player: List[str],
        roll_information_per_player: Optional[List[Optional[Dict[str, Any]]]] = None,
    ) -> Dict[str, Any]:
        """
        Build the game_data dict expected by the dungeon master.

        Args:
            actions_per_player: Required list of actions per investigator (by index).
                               Each player provides an action; each is run through the safety check.
            roll_information_per_player: Optional list of roll info per investigator (by index).
                                         e.g. [{"last_roll": "Spot Hidden", "result": "success", "value": "45"}]

        Returns:
            game_data dict for DungeonMaster.process_game_turn
        """
        if len(actions_per_player) != len(self.investigators):
            raise ValueError(
                f"actions_per_player must have one entry per investigator "
                f"({len(self.investigators)} expected, got {len(actions_per_player)})"
            )
        roll_information_per_player = roll_information_per_player or []
        previous_game_states = self.game_state_nodes[-5:]  # Last 5 nodes for context
        players = []
        for i, inv in enumerate(self.investigators):
            roll_info = (
                roll_information_per_player[i]
                if i < len(roll_information_per_player)
                else None
            )
            # Build base player dict for safety context
            base_player = investigator_to_dict(inv, roll_information=roll_info)
            allowed, final_action = self._safety_check_action(
                actions_per_player[i], base_player, previous_game_states=previous_game_states
            )
            current_action = final_action if allowed and final_action else None
            players.append(
                investigator_to_dict(
                    inv,
                    roll_information=roll_info,
                    current_action=current_action,
                )
            )

        game_info = {
            "current_tension": self.current_tension,
            "current_mood": self.current_mood,
            "current_game_graph": {
                "current_node": self.current_node_id,
                "visited_nodes": self.visited_nodes,
            },
        }
        if self.pending_combat_summary:
            game_info["combat_summary"] = self.pending_combat_summary
            self.pending_combat_summary = None

        if self.tension_enabled and self.tension_runtime is not None:
            tension_feedback = (self.tension_runtime.latest_feedback() or "").strip()
            if tension_feedback:
                game_info["tension_directive"] = tension_feedback
        
        # Compute per-player suggested_next_state (edges) and attach to each player
        for i, player_dict in enumerate(players):
            inv = self.investigators[i]
            player_location = (
                getattr(inv, 'player_location', None)
                or getattr(inv, 'player_node_id', None)
                or getattr(inv, 'current_node', None)
                or self.current_node_id
            )
            # Get edges from this player's current node
            player_dict["suggested_next_state"] = self.get_player_next_states(player_location)
        
        return {
            "players": players,
            "current_state": self.get_current_state_dict(),
            "game_info": game_info,
            "previous_game_states": self.game_state_nodes[-5:],  # Last 5 game state nodes for context
        }

    def run_turn(
        self,
        actions_per_player: List[str],
        roll_information_per_player: Optional[List[Optional[Dict[str, Any]]]] = None,
    ) -> Dict[str, Any]:
        """
        Run one game turn: build game_data and call dungeon master.

        Args:
            actions_per_player: Required list of actions per investigator (one per player).
                               Each action passes through the safety check before being
                               appended to the player JSON for the dungeon master.
            roll_information_per_player: Optional list of roll info per investigator.

        Returns:
            Dungeon master output (scenarios, game_state_update, etc.)
        """
        # Capture the state BEFORE this turn (this is what we'll save in the game state node)
        state_before_turn = self.current_node_id
        print(f"\n=== TURN START ===")
        print(f"Current state: {state_before_turn}")
        print(f"Visited nodes: {self.visited_nodes}")

        if self._is_terminal_node(self.current_node_id):
            output = {
                "scenarios": [],
                "message": "Game has already reached a terminal state.",
                "game_state_update": {
                    "suggested_next_state": self.current_node_id,
                    "tension_change": "0",
                    "mood_change": self.current_mood,
                    "ambient_music": "contemplative_ending.mp3",
                    "handout_image": "none",
                },
            }
            return self._attach_game_over_metadata(output)
        
        if self.combat_state.active:
            output = self._run_combat_round(actions_per_player)

            if output.get("combat_over"):
                self.combat_state.active = False
                end_reason = ((output.get("combat_resolution") or {}).get("end_reason") or "")
                forced_terminal = self._terminal_from_combat_end_reason(end_reason)
                if forced_terminal and forced_terminal in self.node_by_id:
                    self.set_state(forced_terminal)
                if self._is_terminal_node(self.current_node_id):
                    output = self._attach_game_over_metadata(
                        output,
                        reason=end_reason or "combat_terminal",
                    )

            _save_dir = Path(__file__).resolve().parent
            _save_dir.mkdir(parents=True, exist_ok=True)
            (_save_dir / "dm_output.json").write_text(
                json.dumps(output, indent=2), encoding="utf-8"
            )

            # Pass state_at_turn_start for combat path too
            self.add_game_state_node(
                actions_per_player=actions_per_player,
                roll_information_per_player=roll_information_per_player,
                dm_output=output,
                state_at_turn_start=state_before_turn,
            )
            self.save_game_state_to_json()
            
            print(f"\n=== TURN END (COMBAT) ===")
            print(f"State after turn: {self.current_node_id}")
            print(f"Combat active: {self.combat_state.active}")
            print(f"Visited nodes: {self.visited_nodes}\n")
            
            self._submit_tension_update(roll_information_per_player)
            return output

        game_data = self.build_game_data(
            actions_per_player=actions_per_player,
            roll_information_per_player=roll_information_per_player,
        )
        output = self.dungeon_master.process_game_turn(game_data)

        start_combat, enemy_count, reason = self._extract_combat_setup(output)
        if start_combat and not self.combat_state.active and self.combat_engine:
            self.combat_state = self.combat_engine.start_combat(
                enemy_count=enemy_count,
                reason=reason,
            )
            output["combat_mode"] = True
            output["combat_mode_active_next_turn"] = True

        # Save input and output JSONs to the dungeon_master folder
        _save_dir = Path(__file__).resolve().parent
        _save_dir.mkdir(parents=True, exist_ok=True)
        (_save_dir / "dm_input.json").write_text(
            json.dumps(game_data, indent=2), encoding="utf-8"
        )
        (_save_dir / "dm_output.json").write_text(
            json.dumps(output, indent=2), encoding="utf-8"
        )

        # Validate DM output and, if invalid, attempt regeneration repeatedly until valid
        attempt = 1
        try:
            while True:
                validation = dm_validator.validate_dm_output(
                    dm_output=output,
                    current_node_id=self.current_node_id,
                    graph=self.graph,
                )

                if not validation.get("any_invalid"):
                    # success
                    break

                # invalid: prepare regeneration constraints and attempt again
                allowed_set = set()
                for p in validation.get("players", []):
                    for a in p.get("allowed_nodes_within_2_hops", []):
                        allowed_set.add(a)

                regen_constraints = {
                    "allowed_nodes_within_2_hops": sorted(list(allowed_set)),
                    "message": "Too many nodes were skipped; regenerate scenarios that transition only to these nodes or closer.",
                    "attempt": attempt,
                }

                # Don't add these to final output; only use externally for DM re-prompting

                # Save feedback for this attempt
                (_save_dir / f"dm_validation_feedback_attempt_{attempt}.json").write_text(
                    json.dumps(validation, indent=2), encoding="utf-8"
                )

                # Update game_data with regeneration constraints and call DM again
                game_data["regenerate_constraints"] = regen_constraints
                output = self.dungeon_master.process_game_turn(game_data)

                # Save this attempt's output
                (_save_dir / f"dm_output_attempt_{attempt + 1}.json").write_text(
                    json.dumps(output, indent=2), encoding="utf-8"
                )

                attempt += 1

        except Exception:
            output.setdefault("validation", {"error": "validation_failed"})

        # Commit DM's suggested next state so the graph advances for the next turn
        suggested_next_state = None
        if not output.get("validation", {}).get("any_invalid"):
            # Extract suggested_next_node from scenarios (where all players should end up)
            scenarios = output.get("scenarios", [])
            scene_suggestions = []
            if isinstance(scenarios, list):
                for sc in scenarios:
                    suggested_node = sc.get("suggested_next_node")
                    if suggested_node and isinstance(suggested_node, str):
                        scene_suggestions.append(suggested_node)
            
            # Use the most common suggestion from scenarios, or fall back to game_state_update
            if scene_suggestions:
                # All scenarios should suggest the same node; use the first one
                suggested = scene_suggestions[0]
            else:
                suggested = (output.get("game_state_update") or {}).get("suggested_next_state")
            
            print(f"  DM suggested next state: {suggested}")
            if (
                isinstance(suggested, str)
                and suggested.strip()
                and suggested in self.node_by_id
            ):
                print(f"  ✅ STATE TRANSITION: {self.current_node_id} → {suggested}")
                self.set_state(suggested)
                suggested_next_state = suggested
            elif suggested:
                print(f"  ⚠️  Invalid suggested state: '{suggested}' (type={type(suggested)}, in_graph={suggested in self.node_by_id if isinstance(suggested, str) else 'N/A'})")
        else:
            print(f"  ⚠️  Validation failed, keeping state at: {self.current_node_id}")

        if self._is_terminal_node(self.current_node_id):
            output = self._attach_game_over_metadata(output)

        # Apply DM-provided hp/sanity changes per player (if present)
        applied_changes: list[dict] = []
        scenarios = output.get("scenarios") if isinstance(output, dict) else None
        if isinstance(scenarios, list):
            for sc in scenarios:
                # Determine player name from DM output
                pname = sc.get("player_name") or sc.get("player") or sc.get("name")
                if not pname:
                    continue
                inv = next((x for x in self.investigators if x.name == pname), None)
                if not inv:
                    continue

                hp_change = sc.get("hp_change")
                sanity_loss_flag = sc.get("sanity_loss") or sc.get("sanity_loss", False)
                sanity_loss_amount = None

                # Apply HP change if provided (hp_change is additive delta)
                if hp_change is not None:
                    try:
                        delta = int(hp_change)
                    except Exception:
                        try:
                            delta = int(float(hp_change))
                        except Exception:
                            delta = 0
                    try:
                        cur_hp = int(inv.get_hit_points())
                    except Exception:
                        cur_hp = 0
                    new_hp = cur_hp + delta
                    inv.set_hit_points(str(new_hp))

                # If sanity loss indicated, roll d4 (unless amount provided) and deduct
                if sanity_loss_flag:
                    if "sanity_loss_amount" in sc and sc.get("sanity_loss_amount") is not None:
                        try:
                            sanity_loss_amount = int(sc.get("sanity_loss_amount"))
                        except Exception:
                            sanity_loss_amount = None

                    if sanity_loss_amount is None:
                        # roll a d4 using metacontroller roll
                        try:
                            from cthulhu_dm.metacontroller.roll_check import RollDecision
                        except Exception:
                            RollDecision = None

                        if RollDecision is not None:
                            decision = RollDecision(should_roll=True, dice="d4")
                            rr = perform_roll(decision)
                            sanity_loss_amount = rr.value if rr and rr.performed else 0
                        else:
                            sanity_loss_amount = 0

                    try:
                        cur_sanity = int(inv.get_sanity())
                    except Exception:
                        cur_sanity = 0
                    inv.set_sanity(str(max(0, cur_sanity - int(sanity_loss_amount))))

                applied_changes.append(
                    {
                        "player": pname,
                        "hp_change": hp_change,
                        "sanity_loss": bool(sanity_loss_flag),
                        "sanity_loss_amount": sanity_loss_amount,
                    }
                )
                
                # Update player location in state-action graph if suggested_next_node provided
                suggested_node = sc.get("suggested_next_node")
                if suggested_node:
                    # Store player's next node on the investigator object for state tracking
                    setattr(inv, 'player_node_id', suggested_node)
                    applied_changes[-1]["location_update"] = suggested_node

        output["applied_player_changes"] = applied_changes

        # Add a game state node capturing this turn's state and DM output
        # Store the state BEFORE transition so the game state node reflects where players were during this turn
        game_state_node = self.add_game_state_node(
            actions_per_player=actions_per_player,
            roll_information_per_player=roll_information_per_player,
            dm_output=output,
            state_at_turn_start=state_before_turn,
        )

        # Save current game state to disk
        self.save_game_state_to_json()
        
        print(f"\n=== TURN END ===")
        print(f"State after turn: {self.current_node_id}")
        print(f"State transition: {state_before_turn} → {self.current_node_id}")
        print(f"Visited nodes: {self.visited_nodes}\n")

        # Non-blocking: send snapshot to tension director (runs after DM + validator)
        self._submit_tension_update(roll_information_per_player)

        return output

    def transition_to(self, target_node_id: str) -> None:
        """Transition game state to a new node (e.g. after player choice)."""
        self.set_state(target_node_id)

    def add_game_state_node(
        self,
        actions_per_player: List[str],
        roll_information_per_player: Optional[List[Optional[Dict[str, Any]]]] = None,
        dm_output: Optional[Dict[str, Any]] = None,
        state_at_turn_start: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Create and append a new game state node capturing the current turn's state.
        Each node is a snapshot of: players, actions, rolls, location, current_node_id, DM narrative, and unique ID.

        Args:
            actions_per_player: List of actions taken by each player
            roll_information_per_player: Optional roll info per player
            dm_output: Optional DM output (narrative and game state updates)
            state_at_turn_start: The state node ID at the START of this turn (before any transitions)

        Returns:
            The newly created game state node
        """
        node_id = f"state_{self.game_state_node_counter}"
        self.game_state_node_counter += 1
        
        # Use the state at turn start (before transition) for this game state node
        # This ensures the node reflects where players WERE during this turn's actions
        state_for_this_node = state_at_turn_start if state_at_turn_start is not None else self.current_node_id
        
        # Build players list from current investigators (without skills and characteristics)
        # Extract DM narrative if available
        dm_narrative = ""
        if dm_output:
            dm_narrative = dm_output.get("narrative", "")
        
        players = []
        for i, inv in enumerate(self.investigators):
            roll_info = (
                roll_information_per_player[i]
                if roll_information_per_player and i < len(roll_information_per_player)
                else None
            )
            # Build minimal player dict: name, occupation, age, hit_points, sanity, luck, action, roll_info, location, dm_narrative
            player_dict = {
                "name": inv.get_name() if hasattr(inv, 'get_name') else getattr(inv, 'name', ''),
                "occupation": inv.get_occupation() if hasattr(inv, 'get_occupation') else getattr(inv, 'occupation', ''),
                "age": inv.get_age() if hasattr(inv, 'get_age') else getattr(inv, 'age', ''),
                "hit_points": inv.get_hit_points() if hasattr(inv, 'get_hit_points') else getattr(inv, 'hit_points', ''),
                "sanity": inv.get_sanity() if hasattr(inv, 'get_sanity') else getattr(inv, 'sanity', ''),
                "luck": inv.get_luck() if hasattr(inv, 'get_luck') else getattr(inv, 'luck', ''),
                # Use the state captured at turn start, not the current state (which may have transitioned)
                "player_location": state_for_this_node,
                # Per-player state-action graph node - use state_for_this_node (the authoritative source)
                # Only check inv.player_node_id if it was explicitly set this turn via suggested_next_node
                "state_action_graph_node": state_for_this_node,
            }
            # Include assigned role if present
            if hasattr(inv, 'assigned_role') and inv.assigned_role:
                player_dict['assigned_role'] = inv.assigned_role
            if roll_info:
                player_dict["roll_information"] = roll_info
            if i < len(actions_per_player):
                player_dict["current_action"] = actions_per_player[i]
            if dm_narrative:
                player_dict["dm_narrative"] = dm_narrative
            
            # Add per-player suggested_next_state (edges from this player's current node)
            # Use state_for_this_node as the authoritative source for player location
            player_dict["suggested_next_state"] = self.get_player_next_states(state_for_this_node)
            
            players.append(player_dict)
        
        # Create state node with all relevant information
        state_node = {
            "node_id": node_id,
            "turn_number": self.game_state_node_counter,
            "players": players,
            "game_context": {
                "current_tension": self.current_tension,
                "current_mood": self.current_mood,
                "visited_nodes": self.visited_nodes.copy(),
            },
        }
        # Attach DM output and per-player narratives to the state node for richer context
        if dm_output and isinstance(dm_output, dict):
            try:
                # Save the raw dm_output (should be JSON-serializable)
                state_node["dm_output"] = dm_output

                # Collect per-player narratives from DM scenarios (if present)
                scenarios = dm_output.get("scenarios") if isinstance(dm_output, dict) else None
                if isinstance(scenarios, list):
                    narratives = {}
                    for sc in scenarios:
                        pname = sc.get("player_name") or sc.get("player") or sc.get("name")
                        if pname:
                            narratives[pname] = sc.get("narrative")
                    if narratives:
                        state_node["dm_narratives"] = narratives
            except Exception:
                # Non-fatal: do not prevent state node creation if dm_output contains weird types
                pass
        
        self.game_state_nodes.append(state_node)
        return state_node

    def get_game_state_json(self) -> Dict[str, Any]:
        """Return the complete game state as a JSON-serializable dict."""
        return {
            "total_nodes": len(self.game_state_nodes),
            "nodes": self.game_state_nodes,
        }

    def save_game_state_to_json(self, output_path: Optional[str] = None) -> str:
        """
        Save the game state to a JSON file on disk.

        Args:
            output_path: If provided, save to this path. Otherwise use a default in dungeon_master folder.

        Returns:
            Path to the saved file
        """
        if not output_path:
            _save_dir = Path(__file__).resolve().parent
            output_path = str(_save_dir / "game_state.json")
        
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.get_game_state_json(), indent=2), encoding="utf-8")
        return str(path)

    def load_game_state_from_json(self, input_path: str) -> None:
        """
        Load a previously saved game state from JSON file.

        Args:
            input_path: Path to the game state JSON file
        """
        path = Path(input_path)
        if not path.exists():
            raise FileNotFoundError(f"Game state file not found: {input_path}")
        
        data = json.loads(path.read_text(encoding="utf-8"))
        self.game_state_nodes = data.get("nodes", [])
        # Recalculate counter from loaded nodes
        self.game_state_node_counter = len(self.game_state_nodes)

    def run_full_pipeline(
        self,
        actions_per_player: List[str],
        occupations: Optional[List[str]] = None,
        start_node_id: Optional[str] = None,
        roll_information_per_player: Optional[List[Optional[Dict[str, Any]]]] = None,
    ) -> Dict[str, Any]:
        """
        Run a complete pipeline: optionally filter investigators, set start node, run turn.

        Args:
            actions_per_player: Required list of actions per investigator (one per player).
                               Each action is safety-checked before being passed to the DM.
            occupations: If provided, use only investigators with these occupations
            start_node_id: If provided, set current state to this node before running
            roll_information_per_player: Roll info per player for this turn

        Returns:
            Dungeon master output
        """
        if occupations:
            self.investigators = [
                InvestigatorFactory.get_by_occupation(occ) for occ in occupations
            ]
        if start_node_id:
            self.set_state(start_node_id)
        return self.run_turn(
            actions_per_player=actions_per_player,
            roll_information_per_player=roll_information_per_player,
        )

    def interactive_initial_setup(self, num_players: int = 4) -> None:
        """Interactive static setup for the start of the game.

        Prompts for `num_players` names, lets each player choose a role by integer,
        maps role to occupation, and rolls luck for each. This is a static setup (no LLM/API calls).
        """
        # Load scene + character descriptions from data/opening_scene.json
        try:
            opening_path = _DATA_DIR / "opening_scene.json"
            if not opening_path.exists():
                raise FileNotFoundError(f"{opening_path} not found")
            raw = json.loads(opening_path.read_text(encoding="utf-8"))
            chars = raw.get("characters", [])
            scene = raw.get("scene")
            if not chars:
                raise ValueError("No characters defined in opening_scene.json")
        except Exception as e:
            raise RuntimeError(f"Could not load opening_scene.json: {e}")

        # Create mapping from role_id to occupation (expected matching names)
        # Role IDs from opening_scene.json: antiques_dealer, bureau_agent, marine_biologist, artist
        role_to_occupation = {
            "antiques_dealer": "Antiques Dealer",
            "bureau_agent": "Bureau Agent",
            "marine_biologist": "Marine Biologist",
            "artist": "Artist",
        }

        # IS_TEST: fixed assignments — Trisha=1, Raj=2, Khooshrin=3, Tejas=4 (role number = player number)
        if IS_TEST:
            test_assignments = [
                ("Trisha", 1),   # role 1 = Antiques Dealer
                ("Khooshrin", 2),     # role 2 = Bureau Agent
                ("Raj", 3),  # role 3 = Marine Biologist
                ("Tejas", 4),   # role 4 = Artist
            ]
            name_role_pairs = [(name, role_num - 1) for name, role_num in test_assignments[:num_players]]
        else:
            name_role_pairs = None

        new_investigators = []
        assigned_roles: set[int] = set()

        if not IS_TEST:
            print(f"Starting interactive setup for {num_players} players.")
            print("\nAvailable roles:")
            for idx, c in enumerate(chars):
                print(f"  {idx + 1}. {c.get('title')}: {c.get('description', '')}")

        for i in range(1, num_players + 1):
            if name_role_pairs is not None:
                name, role_idx = name_role_pairs[i - 1]
                chosen_role = chars[role_idx]
                assigned_roles.add(role_idx)
            else:
                name = input(f"\nEnter name for Player {i}: ").strip() or f"Player{i}"
                # Ask player to choose a role by integer
                while True:
                    try:
                        role_choice = input(f"  {name}, choose your role (1-{len(chars)}): ").strip()
                        role_idx = int(role_choice) - 1
                        if role_idx < 0 or role_idx >= len(chars):
                            print(f"  Invalid choice. Please enter a number between 1 and {len(chars)}.")
                            continue
                        if role_idx in assigned_roles:
                            role_title = chars[role_idx].get('title', f'Role {role_idx + 1}')
                            print(f"  {role_title} is already taken. Please choose another.")
                            continue
                        assigned_roles.add(role_idx)
                        chosen_role = chars[role_idx]
                        break
                    except ValueError:
                        print(f"  Please enter a valid integer.")

            role_id = chosen_role.get('id')
            occupation = role_to_occupation.get(role_id)
            if occupation:
                try:
                    template = InvestigatorFactory.get_by_occupation(occupation)
                except ValueError:
                    print(f"  Warning: Could not find investigator for occupation '{occupation}'. Using first available.")
                    template = InvestigatorFactory.get_all()[0]
            else:
                print(f"  Warning: No occupation mapping for role '{role_id}'. Using first available.")
                template = InvestigatorFactory.get_all()[0]

            decision = RollDecision(should_roll=True, dice="d100")
            rr: RollResult = perform_roll(decision)
            roll = rr.value if rr and rr.performed else 0

            inv = copy.deepcopy(template)
            inv.name = name
            inv.luck = str(roll)
            setattr(inv, 'assigned_role', {
                'id': chosen_role.get('id'),
                'title': chosen_role.get('title'),
                'description': chosen_role.get('description')
            })

            if not IS_TEST:
                print(f"  Luck roll: {roll}")
            new_investigators.append(inv)

        self.investigators = new_investigators
        print("\nInteractive setup complete. Players:")
        for inv in self.investigators:
            role_title = getattr(inv, 'assigned_role', {}).get('title', 'Unassigned') if hasattr(inv, 'assigned_role') and inv.assigned_role else 'Unassigned'
            print(f" - {inv.name} ({inv.occupation}) (Luck: {inv.luck}) as {role_title}")

        # Display opening scene
        try:
            if scene:
                self.custom_scene_text = scene
                print("\nScene:")
                print(scene)
                print("\n")
        except Exception as e:
            print(f"Warning: could not set opening scene: {e}")


def main():
    """Run the full game loop with voice input and TTS narration.

    Pass --text to fall back to keyboard input instead of speech-to-text.
    """
    use_voice = "--text" not in sys.argv

    pipeline = GamePipeline(
        config_path=DEFAULT_CONFIG,
        pdf_path=DEFAULT_PDF,
        graph_path=DEFAULT_GRAPH_JSON,
    )

    pipeline.ensure_graph_exists()
    pipeline.interactive_initial_setup(num_players=4)

    pipeline.current_tension = "medium"
    pipeline.current_mood = "tense"

    while True:
        actions: List[str] = []
        roll_info: List[Dict[str, Any]] = []
        user_roll = None

        for inv in pipeline.investigators:
            name = inv.get_name()

            if use_voice:
                roll_decision, act = pipeline.get_voice_action_for_player(name, inv)
                print("Roll decision: ", roll_decision)
                print("Action: ", act)
                base_player = investigator_to_dict(inv, roll_information=None)
                context = pipeline._build_controller_context(base_player)
                if roll_decision.should_roll and not roll_decision.action_denied:
                    chosen_skill = roll_decision.skill_or_stat or "Unspecified"
                    print(f"Skill chosen: {chosen_skill}")
                roll_result = perform_roll(roll_decision, user_info=context.character_state)
                if roll_result.performed:
                    print("Roll result: ", roll_result)
            else:
                while True:
                    act = input(
                        f"Action for {name} (type 'exit' to leave, press enter to 'wait'): "
                    ).strip() or "wait"

                    base_player = investigator_to_dict(inv, roll_information=None)
                    allowed, final_action = pipeline._safety_check_action(act, base_player)

                    if not allowed:
                        print("  [Safety Check] That action is not allowed. Please try another action.")
                        continue
                    if final_action and final_action != act:
                        print(f"  [Safety Check] Your action was modified to: {final_action}")
                        act = final_action
                    if act is None:
                        continue

                    # Roll check (same as voice path)
                    context = pipeline._build_controller_context(base_player)
                    try:
                        roll_decision = pipeline.roll_module.decide(act, context=context)
                    except Exception as exc:
                        print(f"  [Roll Check] Failed: {exc}. Try another action.")
                        continue
                    if roll_decision.action_denied:
                        reason = roll_decision.deny_reason or "That action is denied."
                        print(f"  [Roll Check] {reason}")
                        continue
                    if roll_decision.should_roll:
                        chosen_skill = roll_decision.skill_or_stat or "Unspecified"
                        print(f"  Skill chosen: {chosen_skill}")
                    roll_result = perform_roll(roll_decision, user_info=context.character_state)
                    if roll_result.performed:
                        print("  Roll result: ", roll_result)
                    break

            print(f"  Accepted: {name} — {act!r}")
            actions.append(act)
            roll_info.append(roll_result.to_json())

        if all(a.lower() == "exit" for a in actions):
            print("All players exited. Ending game.")
            break

        result = pipeline.run_turn(
            actions_per_player=actions,
            roll_information_per_player=roll_info,
        )
        print(json.dumps(result, indent=2))

        # pipeline.narrate(result)


if __name__ == "__main__":
    main()

"""
Integrated game pipeline: character_state + state_action_graph + safety + RAG dungeon master.

Pipeline flow:
1. Load investigators from initial_character_states.json
2. Load state-action graph from state_action_graph.json (or create from input.pdf)
3. Track game state: current node, tension, mood, visited nodes
4. On each turn: user provides actions per player -> safety check -> append to player JSON
5. Call RAG dungeon master to generate scenarios
6. Optionally apply state transitions based on player choices
"""
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Any
from threading import Thread, Lock
import yaml

# Add src to Python path for direct script execution
_src_dir = Path(__file__).resolve().parent.parent.parent
if str(_src_dir) not in sys.path:
    sys.path.insert(0, str(_src_dir))

from cthulhu_dm.toolkit.character_state import InvestigatorFactory, investigator_to_dict
from cthulhu_dm.toolkit.ambient_media import AmbientMediaController
import copy
from cthulhu_dm.metacontroller.roll import perform_roll, RollResult
from cthulhu_dm.metacontroller.roll_check import RollDecision
from cthulhu_dm.metacontroller import ControllerContext, MetaController, SafetyError
from cthulhu_dm.dungeon_master.dungeon_master import DungeonMaster
from cthulhu_dm.dungeon_master import validator as dm_validator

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
DEFAULT_PDF = str(_DATA_DIR / "input.pdf")
DEFAULT_GRAPH_JSON = str(_DATA_DIR / "state_action_graph.json")
DEFAULT_CHARACTERS = str(_DATA_DIR / "initial_character_states.json")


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
    ):
        """
        Initialize the pipeline.

        Args:
            config_path: Path to config.yaml (Gemini API key)
            pdf_path: Path to input.pdf (rulebook / scenario)
            graph_path: Path to state_action_graph.json
            character_path: Override for initial_character_states.json (uses InvestigatorFactory default if None)
            base_dir: Base directory for relative paths (default: src/)
        """
        self.base_dir = Path(base_dir) if base_dir else Path(__file__).parent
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
        self.media_controller: Optional[AmbientMediaController] = None
        self._media_lock = Lock()

        self._load_graph()
        self._load_investigators()
        self._init_dungeon_master()
        self._init_meta_controller()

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

    def _init_media_controller(self) -> None:
        """Initialize media controller for ambient music and handout images."""
        if self.media_controller is not None:
            return
        auto_open_assets = True
        try:
            config_path = Path(self.config_path)
            if config_path.exists():
                with open(config_path, "r", encoding="utf-8") as f:
                    config = yaml.safe_load(f) or {}
                media_cfg = config.get("media", {}) if isinstance(config, dict) else {}
                if isinstance(media_cfg, dict):
                    auto_open_assets = bool(media_cfg.get("auto_open_assets", True))
        except Exception as exc:
            print(f"Warning: could not read media config, using defaults: {exc}")

        self.media_controller = AmbientMediaController(
            data_dir=_DATA_DIR,
            auto_open_assets=auto_open_assets,
        )

    def _apply_media_update_async(self, output: Dict[str, Any]) -> None:
        """Apply media changes in the background to avoid delaying turn response."""
        if self.media_controller is None:
            return
        try:
            with self._media_lock:
                self.media_controller.apply_from_dm_output(output)
        except Exception as exc:
            print(f"Warning: async media update failed: {exc}")

    def _build_controller_context(self, player_dict: Dict[str, Any]) -> ControllerContext:
        """Build ControllerContext for safety check from a single player's data."""
        character_state = dict(player_dict)
        character_state["location"] = self.current_node_id
        return ControllerContext(
            character_state=character_state,
            state_action_graph=self.graph,
            tension_level=0.5,
        )

    def _safety_check_action(
        self, user_action: str, player_dict: Dict[str, Any]
    ) -> tuple[bool, Optional[str]]:
        """
        Run safety check on player action. Returns (allowed, final_action).
        final_action is the action to use (original or modified); None if rejected.
        """
        if not user_action or not (user_action or "").strip():
            return False, None
        try:
            context = self._build_controller_context(player_dict)
            result = self.meta_controller.check_player_input(user_action.strip(), context=context)
            if result.verdict.value == "REJECTED":
                return False, None
            # ALLOWED or MODIFIED
            final = result.final_input if result.final_input else user_action.strip()
            return True, final
        except SafetyError:
            return False, None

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
        """Set current state by node id."""
        if node_id not in self.node_by_id:
            raise ValueError(f"Unknown node id: {node_id}")
        self.current_node_id = node_id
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
                actions_per_player[i], base_player
            )
            current_action = final_action if allowed and final_action else None
            players.append(
                investigator_to_dict(
                    inv,
                    roll_information=roll_info,
                    current_action=current_action,
                )
            )

        return {
            "players": players,
            "current_state": self.get_current_state_dict(),
            "game_info": {
                "current_tension": self.current_tension,
                "current_mood": self.current_mood,
                "current_game_graph": {
                    "current_node": self.current_node_id,
                    "visited_nodes": self.visited_nodes,
                },
            },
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
        game_data = self.build_game_data(
            actions_per_player=actions_per_player,
            roll_information_per_player=roll_information_per_player,
        )
        if self.media_controller is None:
            self._init_media_controller()
        output = self.dungeon_master.process_game_turn(game_data)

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
                output["validation"] = validation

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

                output["should_regenerate"] = True
                output["regenerate_constraints"] = regen_constraints

                # Save feedback for this attempt
                (_save_dir / f"dm_validation_feedback_attempt_{attempt}.json").write_text(
                    json.dumps(output["validation"], indent=2), encoding="utf-8"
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

        game_state_update = output.get("game_state_update", {}) if isinstance(output, dict) else {}
        if isinstance(game_state_update, dict):
            suggested_next_state = game_state_update.get("suggested_next_state")
            if isinstance(suggested_next_state, str):
                suggested_next_state = suggested_next_state.strip()
                if suggested_next_state and suggested_next_state != self.current_node_id:
                    if suggested_next_state in self.node_by_id:
                        self.transition_to(suggested_next_state)

        if self.media_controller is not None and isinstance(output, dict):
            Thread(
                target=self._apply_media_update_async,
                args=(output,),
                daemon=True,
            ).start()

        return output

    def transition_to(self, target_node_id: str) -> None:
        """Transition game state to a new node (e.g. after player choice)."""
        self.set_state(target_node_id)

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
        and rolls luck for each. This is a static setup (no LLM/API calls).
        """
        if self.media_controller is None:
            self._init_media_controller()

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

        templates = InvestigatorFactory.get_all()
        if not templates:
            raise RuntimeError("No investigator templates available for interactive setup.")

        template = templates[0]
        new_investigators = []
        assigned_roles = set()  # Track which roles have been assigned
        
        print(f"Starting interactive setup for {num_players} players.")
        print("\nAvailable roles:")
        for idx, c in enumerate(chars):
            print(f"  {idx + 1}. {c.get('title')}: {c.get('description', '')}")

        for i in range(1, num_players + 1):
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
                    # Valid and unique choice
                    assigned_roles.add(role_idx)
                    chosen_role = chars[role_idx]
                    break
                except ValueError:
                    print(f"  Please enter a valid integer.")
            
            # Perform an automated luck roll using the metacontroller roll.perform_roll
            decision = RollDecision(should_roll=True, dice="d100")
            rr: RollResult = perform_roll(decision)
            roll = rr.value if rr and rr.performed else 0

            inv = copy.deepcopy(template)
            inv.name = name
            inv.luck = str(roll)
            # Attach the chosen role to this investigator
            setattr(inv, 'assigned_role', {
                'id': chosen_role.get('id'),
                'title': chosen_role.get('title'),
                'description': chosen_role.get('description')
            })
            
            print(f"  Luck roll: {roll}")
            new_investigators.append(inv)

        self.investigators = new_investigators
        print("\nInteractive setup complete. Players:")
        for inv in self.investigators:
            role_title = getattr(inv, 'assigned_role', {}).get('title', 'Unassigned') if hasattr(inv, 'assigned_role') and inv.assigned_role else 'Unassigned'
            print(f" - {inv.name} (Luck: {inv.luck}) as {role_title}")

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
    """Example: run pipeline with default data."""
    pipeline = GamePipeline(
        config_path=DEFAULT_CONFIG,
        pdf_path=DEFAULT_PDF,
        graph_path=DEFAULT_GRAPH_JSON,
    )

    # Ensure graph exists (create from PDF if missing)
    pipeline.ensure_graph_exists()

    # Interactive initial setup (static: ask for names and luck rolls)
    pipeline.interactive_initial_setup(num_players=4)

    pipeline.current_tension = "medium"
    pipeline.current_mood = "tense"

    # Game loop: continue until ALL players enter 'exit' as their action
    active = True
    while True:
        actions = []
        roll_info = []
        for inv in pipeline.investigators:
            # Get action input and pass through safety checker
            while True:
                act = input(f"Action for {inv.get_name()} (type 'exit' to leave, press enter to 'wait'): ").strip()
                act = act or "wait"
                
                # Build base player dict for safety context
                base_player = investigator_to_dict(inv, roll_information=None)
                allowed, final_action = pipeline._safety_check_action(act, base_player)
                
                if not allowed:
                    print(f"  [Safety Check] That action is not allowed. Please try another action.")
                    continue
                if final_action and final_action != act:
                    print(f"  [Safety Check] Your action was modified to: {final_action}")
                    act = final_action
                break
            
            actions.append(act)
            roll_info.append({"last_roll": "Luck Roll", "result": "static", "value": inv.get_luck(), "difficulty": "n/a"})

        # If every player chose to exit, terminate the loop and end the game
        if all(a.lower() == "exit" for a in actions):
            print("All players exited. Ending game.")
            break

        # Otherwise, run a turn (we pass 'exit' as-is so DM can handle it if desired)
        result = pipeline.run_turn(
            actions_per_player=actions,
            roll_information_per_player=roll_info,
        )
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

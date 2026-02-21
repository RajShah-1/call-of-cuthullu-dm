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

# Add src to Python path for direct script execution
_src_dir = Path(__file__).resolve().parent.parent.parent
if str(_src_dir) not in sys.path:
    sys.path.insert(0, str(_src_dir))

from cthulhu_dm.toolkit.character_state import InvestigatorFactory, investigator_to_dict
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

        self.investigators: List[Any] = []
        self.dungeon_master: Optional[DungeonMaster] = None
        self.meta_controller: Optional[MetaController] = None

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


def main():
    """Example: run pipeline with default data."""
    pipeline = GamePipeline(
        config_path=DEFAULT_CONFIG,
        pdf_path=DEFAULT_PDF,
        graph_path=DEFAULT_GRAPH_JSON,
    )

    # Ensure graph exists (create from PDF if missing)
    pipeline.ensure_graph_exists()

    # Optionally start at a specific node
    pipeline.set_state("north_pier_arrival")
    pipeline.current_tension = "medium"
    pipeline.current_mood = "tense"

    # Example roll info and actions for each investigator
    roll_info = [
        {"last_roll": "Track", "result": "success", "value": "35", "difficulty": "regular"},
        {"last_roll": "Spot Hidden", "result": "failure", "value": "72", "difficulty": "regular"},
    ]
    actions = [
        "I follow the footprints toward the thicket",
        "I search the wreckage for anything useful",
        "I investigate the area for clues",
        "I search the wreckage for anything useful",
    ]

    result = pipeline.run_turn(
        actions_per_player=actions,
        roll_information_per_player=roll_info,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

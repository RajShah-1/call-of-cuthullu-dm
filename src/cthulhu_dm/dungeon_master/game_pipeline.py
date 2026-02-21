"""
Integrated game pipeline: character_state + state_action_graph + RAG dungeon master.

Pipeline flow:
1. Load investigators from initial_character_states.json
2. Load state-action graph from state_action_graph.json (or create from input.pdf)
3. Track game state: current node, tension, mood, visited nodes
4. On each turn: build game_data from current state + graph + investigators
5. Call RAG dungeon master to generate scenarios
6. Optionally apply state transitions based on player choices
"""
import json
from pathlib import Path
from typing import Dict, List, Optional, Any

from character_state import InvestigatorFactory, investigator_to_dict
from create_state_action_graph import create_state_action_graph
from dungeon_master import DungeonMaster


# Default paths (relative to src/)
DEFAULT_CONFIG = "config.yaml"
DEFAULT_PDF = "input.pdf"
DEFAULT_GRAPH_JSON = "state_action_graph.json"
DEFAULT_CHARACTERS = "initial_character_states.json"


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

        self._load_graph()
        self._load_investigators()
        self._init_dungeon_master()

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

    def ensure_graph_exists(self) -> None:
        """Create state-action graph from PDF if it does not exist."""
        path = Path(self.graph_path)
        if path.exists():
            return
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
        roll_information_per_player: Optional[List[Optional[Dict[str, Any]]]] = None,
    ) -> Dict[str, Any]:
        """
        Build the game_data dict expected by the dungeon master.

        Args:
            roll_information_per_player: Optional list of roll info per investigator (by index).
                                         e.g. [{"last_roll": "Spot Hidden", "result": "success", "value": "45"}]

        Returns:
            game_data dict for DungeonMaster.process_game_turn
        """
        roll_information_per_player = roll_information_per_player or []
        players = []
        for i, inv in enumerate(self.investigators):
            roll_info = (
                roll_information_per_player[i]
                if i < len(roll_information_per_player)
                else None
            )
            players.append(investigator_to_dict(inv, roll_information=roll_info))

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
        roll_information_per_player: Optional[List[Optional[Dict[str, Any]]]] = None,
    ) -> Dict[str, Any]:
        """
        Run one game turn: build game_data and call dungeon master.

        Args:
            roll_information_per_player: Optional list of roll info per investigator.

        Returns:
            Dungeon master output (scenarios, game_state_update, etc.)
        """
        game_data = self.build_game_data(roll_information_per_player)
        return self.dungeon_master.process_game_turn(game_data)

    def transition_to(self, target_node_id: str) -> None:
        """Transition game state to a new node (e.g. after player choice)."""
        self.set_state(target_node_id)

    def run_full_pipeline(
        self,
        occupations: Optional[List[str]] = None,
        start_node_id: Optional[str] = None,
        roll_information_per_player: Optional[List[Optional[Dict[str, Any]]]] = None,
    ) -> Dict[str, Any]:
        """
        Run a complete pipeline: optionally filter investigators, set start node, run turn.

        Args:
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
        return self.run_turn(roll_information_per_player)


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

    # Example roll info for each investigator
    roll_info = [
        {"last_roll": "Track", "result": "success", "value": "35", "difficulty": "regular"},
        {"last_roll": "Spot Hidden", "result": "failure", "value": "72", "difficulty": "regular"},
    ]

    result = pipeline.run_turn(roll_information_per_player=roll_info)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

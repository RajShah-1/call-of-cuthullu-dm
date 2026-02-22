"""
Simple RAG test: same flow as the dungeon master (build_retrieval_query + search_relevant_rules).
Run from repo root: python -m cthulhu_dm.dungeon_master.test_rag
Requires a pre-built store: python -m cthulhu_dm.data.scripts.build_rag_store
"""
from pathlib import Path
import sys

# Run from repo root with PYTHONPATH=src
_THIS_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _THIS_DIR.parent.parent.parent
_STORE_PATH = _PROJECT_ROOT / "faiss"


def _game_data_like_dungeon_master(
    *,
    current_mood: str = "tense",
    player_location: str = "Rowboat at sea",
    possible_next_events: list[str] | None = None,
) -> dict:
    """Minimal game_data in the shape the dungeon master receives."""
    return {
        "players": [],
        "current_state": {
            "location": "adrift_in_lifeboat",
            "world_state": "",
            "scene_description": player_location,
            "player_location": player_location,
            "available_clues": [],
            "possible_next_events": possible_next_events or ["environmental_hazard_wreckage", "north_pier_arrival"],
            "next_states": [],
        },
        "game_info": {
            "current_tension": "medium",
            "current_mood": current_mood,
            "current_game_graph": {"current_node": "adrift_in_lifeboat", "visited_nodes": []},
        },
        "previous_game_states": [],
    }


def main() -> int:
    if not _STORE_PATH.is_dir():
        print(f"RAG store not found at {_STORE_PATH}. Run: python -m cthulhu_dm.data.scripts.build_rag_store")
        return 1

    from cthulhu_dm.dungeon_master.rag_system import RAGSystem, build_retrieval_query

    store_path = str(_STORE_PATH)
    game_data = _game_data_like_dungeon_master()

    # 1. build_retrieval_query returns natural-language string
    query = build_retrieval_query(game_data)
    assert isinstance(query, str), "query must be str"
    assert "tense" in query and "Rowboat" in query, "query should contain mood and location"
    print("query:", query)

    # 2. RAGSystem loads and matches standalone query
    rag = RAGSystem(store_path=store_path)
    assert rag.build_retrieval_query(game_data) == query, "RAGSystem.build_retrieval_query should match"

    # 3. Same flow as DM: query -> search_relevant_rules -> list of {text, page}
    results = rag.search_relevant_rules(query, top_k=5)
    assert isinstance(results, list), "results must be list"
    for r in results:
        assert "text" in r and "page" in r and isinstance(r["text"], str)
    assert len(results) <= 5
    assert len(results) > 0, "expected at least one chunk from scenario store"
    print(f"search_relevant_rules: {len(results)} chunks")
    for i, r in enumerate(results, 1):
        print(f"--- result {i} ---")
        print(r["text"].strip())
        print()

    # 4. DM-style rules text
    rules_text = "\n\n".join([f"Page {r['page']}: {r['text']}" for r in results])
    assert isinstance(rules_text, str)
    print("rules_text length:", len(rules_text))

    # 5. validate_scenario
    out = rag.validate_scenario("Investigators swim toward Beacon Island.", {"current_mood": "tense"})
    assert "valid" in out and "relevant_rules" in out and "rules_summary" in out
    assert isinstance(out["relevant_rules"], list)
    print("validate_scenario: valid =", out["valid"])

    print("RAG test OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())

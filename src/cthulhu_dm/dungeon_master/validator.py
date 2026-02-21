"""Validate dungeon master outputs against the state-action graph.

Provides functions to ensure suggested next states for players are at most
two hops away from the current node. If a suggested state is farther than
two hops the validator will return detailed feedback including the shortest
path and the intermediate nodes that were skipped.
"""
from collections import deque
from typing import Dict, List, Optional, Any, Tuple


def _build_adjacency(graph: Dict[str, Any]) -> Dict[str, List[str]]:
    adj: Dict[str, List[str]] = {}
    for n in graph.get("nodes", []):
        adj[n["id"]] = []
    for e in graph.get("edges", []):
        src = e.get("source")
        tgt = e.get("target")
        if src is None or tgt is None:
            continue
        if src not in adj:
            adj[src] = []
        adj[src].append(tgt)
    return adj


def shortest_path(adj: Dict[str, List[str]], start: str, goal: str) -> Optional[List[str]]:
    """Return shortest path (list of node ids) from start to goal, or None."""
    if start == goal:
        return [start]
    q = deque([[start]])
    seen = {start}
    while q:
        path = q.popleft()
        node = path[-1]
        for nb in adj.get(node, []):
            if nb in seen:
                continue
            new_path = list(path) + [nb]
            if nb == goal:
                return new_path
            seen.add(nb)
            q.append(new_path)
    return None


def _extract_player_suggested_nodes(dm_output: Dict[str, Any]) -> List[Tuple[int, Optional[str]]]:
    """Try to extract per-player suggested next node ids from DM output.

    Returns list of tuples: (player_index, suggested_node_id or None)
    """
    result: List[Tuple[int, Optional[str]]] = []
    players = dm_output.get("players")
    if isinstance(players, list) and players:
        for i, p in enumerate(players):
            if not isinstance(p, dict):
                result.append((i, None))
                continue
            # common keys that might contain a suggested next node id
            for key in ("next_state", "suggested_state", "state_id", "location", "location_id", "target_state"):
                if key in p and isinstance(p[key], str):
                    result.append((i, p[key]))
                    break
            else:
                result.append((i, None))
        return result

    # fallback: top-level keys
    for key in ("next_node", "next_state", "suggested_state"):
        val = dm_output.get(key)
        if isinstance(val, str):
            # single suggested node for whole scene; map to player 0
            result.append((0, val))
            return result
    # next_states list
    ns = dm_output.get("next_states")
    if isinstance(ns, list):
        for i, item in enumerate(ns):
            if isinstance(item, str):
                result.append((i, item))
            elif isinstance(item, dict) and "state_id" in item:
                result.append((i, item.get("state_id")))
            else:
                result.append((i, None))
        return result

    return result


def validate_dm_output(
    dm_output: Dict[str, Any],
    current_node_id: str,
    graph: Dict[str, Any],
) -> Dict[str, Any]:
    """Validate DM output and return structured validation results.

    The return value contains per-player entries with keys:
      - player_index: int
      - suggested_node: Optional[str]
      - valid: bool
      - hops: int (0 for same node, or number of edges)
      - path: list of node ids for shortest path (may be None if unreachable)
      - skipped_nodes: list of node ids skipped (path[1:-1])
      - allowed_nodes_within_2_hops: list of node ids reachable within <=2 hops

    If no explicit suggested states are found the function returns an empty
    "players" list and an informational message.
    """
    adj = _build_adjacency(graph)

    player_nodes = _extract_player_suggested_nodes(dm_output)

    # compute nodes reachable within <=2 hops from current
    allowed_within_2 = set()
    # BFS up to depth 2
    q = deque([(current_node_id, 0)])
    seen = {current_node_id}
    while q:
        node, depth = q.popleft()
        if depth > 0:
            allowed_within_2.add(node)
        if depth >= 2:
            continue
        for nb in adj.get(node, []):
            if nb in seen:
                continue
            seen.add(nb)
            q.append((nb, depth + 1))

    players_result = []
    any_invalid = False
    for idx, suggested in player_nodes:
        entry: Dict[str, Any] = {
            "player_index": idx,
            "suggested_node": suggested,
            "valid": True,
            "hops": 0,
            "path": None,
            "skipped_nodes": [],
            "allowed_nodes_within_2_hops": sorted(list(allowed_within_2)),
        }
        if suggested is None:
            # nothing to validate for this player
            players_result.append(entry)
            continue

        path = shortest_path(adj, current_node_id, suggested)
        entry["path"] = path
        if path is None:
            entry["valid"] = False
            entry["hops"] = -1
            entry["error"] = "unreachable"
            any_invalid = True
        else:
            hops = len(path) - 1
            entry["hops"] = hops
            if hops > 2:
                entry["valid"] = False
                # intermediate nodes are ones skipped by jumping
                entry["skipped_nodes"] = path[1:-1]
                entry["error"] = "too_many_hops"
                any_invalid = True
        players_result.append(entry)

    result = {
        "current_node": current_node_id,
        "any_invalid": any_invalid,
        "players": players_result,
    }
    if any_invalid:
        result["message"] = "One or more suggested transitions jump more than 2 hops or are unreachable."
    else:
        result["message"] = "All suggested transitions are within 2 hops or equal to the current node."
    return result

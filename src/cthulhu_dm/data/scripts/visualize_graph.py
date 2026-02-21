"""
Visualize a state-action graph saved as JSON.

Expected JSON shape:
{
  "nodes": [{"id": "...", "world_state": "...", "player_location": "...", ...}],
  "edges": [{"source":"...", "target":"...", "action":"...", "conditions":"...", "probabilistic":true}]
}

Usage:
  python viz_graph.py path/to/graph.json
  python viz_graph.py path/to/graph.json --html out.html
  python viz_graph.py path/to/graph.json --png out.png
"""

import argparse
import json
import math
from pathlib import Path

import networkx as nx


def _wrap(text: str, width: int = 42) -> str:
    if not text:
        return ""
    words = text.split()
    lines, cur = [], []
    cur_len = 0
    for w in words:
        if cur_len + len(w) + (1 if cur else 0) <= width:
            cur.append(w)
            cur_len += len(w) + (1 if cur_len else 0)
        else:
            lines.append(" ".join(cur))
            cur = [w]
            cur_len = len(w)
    if cur:
        lines.append(" ".join(cur))
    return "\n".join(lines)


def load_graph(json_path: Path) -> nx.DiGraph:
    data = json.loads(json_path.read_text(encoding="utf-8"))
    if "nodes" not in data or "edges" not in data:
        raise ValueError("JSON must contain top-level 'nodes' and 'edges'.")

    G = nx.DiGraph()

    # Add nodes
    for n in data["nodes"]:
        nid = n.get("id")
        if not nid:
            raise ValueError("Every node must have an 'id'.")
        G.add_node(nid, **n)

    # Add edges
    for e in data["edges"]:
        src = e.get("source")
        tgt = e.get("target")
        if not src or not tgt:
            raise ValueError("Every edge must have 'source' and 'target'.")
        # ensure nodes exist even if missing from nodes list
        if src not in G:
            G.add_node(src, id=src)
        if tgt not in G:
            G.add_node(tgt, id=tgt)
        G.add_edge(src, tgt, **e)

    return G


def build_labels(G: nx.DiGraph, max_action_chars: int = 60):
    # Node label: id + location + terminal marker
    node_labels = {}
    for nid, attrs in G.nodes(data=True):
        loc = attrs.get("player_location", "")
        terminal = attrs.get("is_terminal", False)
        parts = [nid]
        if loc:
            parts.append(f"@ {loc}")
        if terminal:
            parts.append("[TERMINAL]")
        node_labels[nid] = "\n".join(parts)

    # Edge label: action (+ conditions if present)
    edge_labels = {}
    for u, v, attrs in G.edges(data=True):
        action = (attrs.get("action") or "").strip()
        cond = (attrs.get("conditions") or "").strip()
        prob = attrs.get("probabilistic", False)

        label = action
        if cond:
            label = f"{label}\nif {cond}" if label else f"if {cond}"
        if prob:
            label = f"{label}\n(prob)" if label else "(prob)"

        if len(label) > max_action_chars:
            label = label[: max_action_chars - 3] + "..."
        edge_labels[(u, v)] = _wrap(label, 32)

    return node_labels, edge_labels


def draw_png(G: nx.DiGraph, out_png: Path):
    import matplotlib.pyplot as plt

    # Layout: spring is ok for medium graphs; for large graphs, use graphviz if installed.
    try:
        # If pygraphviz is available, this usually looks better
        pos = nx.nx_agraph.graphviz_layout(G, prog="dot")
    except Exception:
        pos = nx.spring_layout(G, k=1.0 / math.sqrt(max(G.number_of_nodes(), 1)), seed=7)

    node_labels, edge_labels = build_labels(G)

    terminals = {n for n, a in G.nodes(data=True) if a.get("is_terminal", False)}
    non_terminals = [n for n in G.nodes() if n not in terminals]

    plt.figure(figsize=(18, 10))
    nx.draw_networkx_nodes(G, pos, nodelist=non_terminals, node_size=1400)
    if terminals:
        nx.draw_networkx_nodes(G, pos, nodelist=list(terminals), node_size=1600)

    nx.draw_networkx_edges(G, pos, arrows=True, arrowstyle="-|>", arrowsize=18, width=1.2)
    nx.draw_networkx_labels(G, pos, labels=node_labels, font_size=8)

    # Edge labels can get cluttered; enable if you want
    nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_size=7, label_pos=0.5)

    plt.axis("off")
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    print(f"Wrote {out_png}")


def draw_html(G: nx.DiGraph, out_html: Path):
    """
    Interactive HTML with pyvis (pip install pyvis).
    """
    try:
        from pyvis.network import Network
    except ImportError as e:
        raise SystemExit(
            "pyvis is required for HTML output. Install with: pip install pyvis"
        ) from e

    net = Network(height="850px", width="100%", directed=True, bgcolor="#ffffff")
    net.toggle_physics(True)

    # Add nodes with hover details
    for nid, attrs in G.nodes(data=True):
        title = []
        title.append(f"<b>{nid}</b>")
        if attrs.get("player_location"):
            title.append(f"Location: {attrs['player_location']}")
        if attrs.get("world_state"):
            title.append(f"World: {_wrap(attrs['world_state'], 80).replace(chr(10), '<br>')}")
        if attrs.get("available_clues"):
            title.append("Clues: " + ", ".join(attrs["available_clues"]))
        if attrs.get("possible_events"):
            title.append("Events: " + ", ".join(attrs["possible_events"]))
        if attrs.get("is_terminal", False):
            title.append("<b>TERMINAL</b>")

        net.add_node(
            nid,
            label=nid,
            title="<br>".join(title),
            shape="box",
        )

    # Add edges
    for u, v, attrs in G.edges(data=True):
        action = (attrs.get("action") or "").strip()
        cond = (attrs.get("conditions") or "").strip()
        prob = attrs.get("probabilistic", False)
        label = action
        if cond:
            label = f"{label} | if {cond}" if label else f"if {cond}"
        if prob:
            label = f"{label} | prob" if label else "prob"

        net.add_edge(u, v, label=label, title=label, arrows="to")

    net.show_buttons(filter_=["physics"])
    net.write_html(str(out_html))
    print(f"Wrote {out_html}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("json_path", type=str, help="Path to graph JSON file")
    ap.add_argument("--png", type=str, default="", help="Write PNG image (static)")
    ap.add_argument("--html", type=str, default="", help="Write HTML (interactive)")
    args = ap.parse_args()

    G = load_graph(Path(args.json_path))

    if not args.png and not args.html:
        # default interactive
        out = Path("graph.html")
        draw_html(G, out)
        return

    if args.png:
        draw_png(G, Path(args.png))
    if args.html:
        draw_html(G, Path(args.html))


if __name__ == "__main__":
    main()
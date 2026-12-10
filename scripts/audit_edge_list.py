"""Check the edges a model listed (edge-list prompt) against the true edges.

Usage:
    python scripts/audit_edge_list.py configs/fu8_edge_list_directed_B.yaml

Run evaluate_experiment.py first: this script reads its scored_responses.csv.

For every answer it compares the listed "(node, node)" pairs with the graph. Each listed
pair is matched to at most one true edge, and each true edge is used only once:
    listed      number of pairs in the list
    dups        extra entries for an edge that is already matched, also if the second entry
                has the opposite direction, e.g. (A, B) and (B, A) for the single edge A->B;
                repeated invented pairs count too
    reversed    directed only: matched, but in the opposite direction
    invented    listed pairs that are no edge in either direction (counted once per node pair)
    missed      true edges without a matching pair (in any direction)
    ghost_nodes listed names that are no node of the graph (e.g. an edge label "R3")
    list_exact  the list holds every edge once, nothing missed or invented (direction ignored)
    count_matches_list  final number = length of the model's own list
Stars only:
    hub_invented  invented or duplicated pairs that touch the hub
    leaf_invented invented pairs between two leaves

Writes edge_list_audit.csv to the config's output_dir and prints a summary.
"""

import json
import re
import sys
from collections import Counter

import pandas as pd

from graph_mllm.config import load_config
from graph_mllm.paths import PROJECT_ROOT

PAIR = re.compile(r"\(\s*([A-Za-z0-9]+)\s*,\s*([A-Za-z0-9]+)\s*\)")
GRAPHS = PROJECT_ROOT / "data/generated/vgcure_style/graphs.jsonl"


def listed_pairs(text):
    """All (a, b) pairs before the final "Answer:" line."""
    text = str(text).rsplit("</think>", 1)[-1]
    text = text.rsplit("Answer:", 1)[0]
    return PAIR.findall(text)


def match_pairs(pairs, true, directed):
    """Match every listed pair to at most one true edge, and use each true edge only once.

    1. Pairs with the correct direction (undirected: order ignored) are matched first.
    2. A remaining pair can match an unused edge in the opposite direction (reversed arrow).
    3. What is left is a duplicate if its two nodes are connected by an edge or the same
       node pair was already invented; otherwise it is invented.

    So if the graph has only A->B, the list (A, B), (B, A) is one match and one duplicate.
    If the graph has both A->B and B->A, the same list is two correct matches.

    Returns (number matched, number of those reversed, duplicate pairs, invented pairs).
    """
    key = (lambda p: p) if directed else (lambda p: tuple(sorted(p)))
    unused = Counter(key(p) for p in true)
    connected = {frozenset(p) for p in true}

    # 1. Correct direction
    matched, rest = 0, []
    for pair in pairs:
        if unused[key(pair)] > 0:
            unused[key(pair)] -= 1
            matched += 1
        else:
            rest.append(pair)

    # 2. Reversed arrows, 3. duplicates and invented pairs
    reversed_, dups, invented, seen_invented = 0, [], [], set()
    for pair in rest:
        if directed and unused[pair[::-1]] > 0:
            unused[pair[::-1]] -= 1
            matched += 1
            reversed_ += 1
        elif frozenset(pair) in connected or frozenset(pair) in seen_invented:
            dups.append(pair)
        else:
            invented.append(pair)
            seen_invented.add(frozenset(pair))
    return matched, reversed_, dups, invented


def audit(row, graph):
    directed = graph["direction"] == "directed"
    true = [(u, v) for u, v, _ in graph["edges"]]
    nodes = set(graph["nodes"])
    pairs = listed_pairs(row["full_response"])
    matched, reversed_, dups, invented = match_pairs(pairs, true, directed)
    missed = len(true) - matched
    ghosts = {n for p in pairs for n in p if n not in nodes}
    # Every listed pair is either matched, a duplicate or invented.
    assert len(pairs) == matched + len(dups) + len(invented)

    result = {
        "graph_id": row["graph_id"], "family": row["family"], "direction": row["direction"],
        "m": len(true), "listed": len(pairs), "dups": len(dups), "missed": missed,
        "invented": len(invented), "reversed": reversed_, "ghost_nodes": len(ghosts),
        "final": row["parsed"], "correct": row["correct"],
        "list_exact": not (dups or missed or invented),   # direction errors do not change the count
        "count_matches_list": str(row["parsed"]) == str(len(pairs)),
        "edge_range": row["edge_range"],
        "hub_invented": None, "leaf_invented": None,
    }
    if graph["family"] == "star":
        hub = max(graph["degrees"], key=graph["degrees"].get)
        result["hub_invented"] = sum(hub in p for p in invented + dups)
        result["leaf_invented"] = sum(hub not in p for p in invented)
    return result


def main(config_path):
    config = load_config(config_path)
    output_dir = config["output_dir"]
    with open(GRAPHS, encoding="utf-8") as file:
        graphs = {g["graph_id"]: g for g in map(json.loads, file)}
    scored = pd.read_csv(output_dir / "scored_responses.csv", dtype={"parsed": str})
    table = pd.DataFrame([audit(row, graphs[row["graph_id"]]) for _, row in scored.iterrows()])
    table.to_csv(output_dir / "edge_list_audit.csv", index=False)

    print(table.groupby("edge_range", observed=True)[
        ["correct", "list_exact", "count_matches_list", "missed", "invented", "dups",
         "reversed", "ghost_nodes"]].mean().round(2).to_string())
    wrong = table[~table["correct"]]
    print(f"\n{len(wrong)} wrong answers: {(~wrong['list_exact']).sum()} with a wrong list, "
          f"{(~wrong['count_matches_list']).sum()} where the number differs from the list length")
    stars = table[table["family"] == "star"]
    if len(stars):
        print("\nStars:")
        print(stars.groupby("direction")[["correct", "list_exact", "hub_invented", "leaf_invented",
                                          "dups", "reversed", "ghost_nodes"]].mean().round(2)
              .to_string())
    print(f"\nWritten to {output_dir / 'edge_list_audit.csv'}")


if __name__ == "__main__":
    main(sys.argv[1])

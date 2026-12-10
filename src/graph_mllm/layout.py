"""Node positions and readability measures for a drawn graph.

A "readable" layout removes drawing *errors* that make a graph ambiguous,
but keeps its natural visual complexity:

    hard constraints (errors)       kept as they are (complexity)
    - no edge passes through a      - edge crossings
      node it doesn't belong to     - density, edge lengths, angles
      (looks like two edges)
    - no two edges lie on top of
      each other (look like one)

Graphviz is run with seeds 1, 2, 3, ... and the FIRST layout that meets both
constraints is kept. Crossings are deliberately not minimised, so readable
drawings are not simply easier; they are measured and stored instead, so
their effect can be analysed. Only the graph structure is used, never model
answers, so the selection cannot favour a model.

All node sizes are fixed (Graphviz default ellipse, 0.75 x 0.5 inch), so a
layout only changes *where* things are, never *how big* they are.
"""

import json
import math

import graphviz

from graph_mllm.paths import ensure_graphviz_on_path

# Fixed node size in inches (the Graphviz default) and in points (1 in = 72 pt).
NODE_ATTRS = {"fixedsize": "true", "width": "0.75", "height": "0.5"}
NODE_HALF_WIDTH, NODE_HALF_HEIGHT = 27.0, 18.0
CLEARANCE = 6.0         # an edge closer than this to a node's outline counts as touching it
OVERLAP_DISTANCE = 4.0  # two edges closer than this (points) ...
OVERLAP_LENGTH = 25.0   # ... along at least this length (points) lie on top of each other


def compute_positions(record, engine, graph_attr):
    """Let Graphviz place the nodes (no labels drawn); return {node: (x, y)} in points."""
    ensure_graphviz_on_path()
    graph_class = graphviz.Digraph if record["direction"] == "directed" else graphviz.Graph
    dot = graph_class(engine=engine, graph_attr=graph_attr, node_attr=NODE_ATTRS)
    for node in record["nodes"]:
        dot.node(node, label="")
    for source, target, _ in record["edges"]:
        dot.edge(source, target)
    layout = json.loads(dot.pipe(format="json"))
    return {obj["name"]: tuple(map(float, obj["pos"].split(","))) for obj in layout["objects"]}


def _passes_through(start, end, center):
    """Does the straight edge start->end touch the (enlarged) node ellipse at center?"""
    (x1, y1), (x2, y2), (cx, cy) = start, end, center
    a, b = NODE_HALF_WIDTH + CLEARANCE, NODE_HALF_HEIGHT + CLEARANCE
    for step in range(101):  # check 101 points along the edge
        t = step / 100
        x, y = x1 + t * (x2 - x1), y1 + t * (y2 - y1)
        if ((x - cx) / a) ** 2 + ((y - cy) / b) ** 2 < 1:
            return True
    return False


def _inside_node(point, center):
    (x, y), (cx, cy) = point, center
    return ((x - cx) / NODE_HALF_WIDTH) ** 2 + ((y - cy) / NODE_HALF_HEIGHT) ** 2 < 1


def _distance_to_segment(point, start, end):
    (px, py), (x1, y1), (x2, y2) = point, start, end
    dx, dy = x2 - x1, y2 - y1
    length_sq = dx * dx + dy * dy
    t = 0.0 if length_sq == 0 else max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / length_sq))
    return math.dist(point, (x1 + t * dx, y1 + t * dy))


def _edges_overlap(edge_a, edge_b, positions):
    """Do two straight edges run on top of each other for a visible stretch?

    Walks along edge_a (outside its end nodes) and measures how much of it
    lies within OVERLAP_DISTANCE of edge_b. Also catches two edges leaving
    the same node in almost the same direction.
    """
    (u, v), (w, z) = edge_a, edge_b
    start, end = positions[u], positions[v]
    length = math.dist(start, end)
    steps = max(int(length / 2), 1)  # one sample every ~2 points
    close = 0
    for step in range(steps + 1):
        t = step / steps
        point = (start[0] + t * (end[0] - start[0]), start[1] + t * (end[1] - start[1]))
        if _inside_node(point, start) or _inside_node(point, end):
            continue  # inside the end nodes edges always meet; not an overlap
        if _distance_to_segment(point, positions[w], positions[z]) < OVERLAP_DISTANCE:
            close += 1
    return close * (length / steps) >= OVERLAP_LENGTH


def _segments_cross(p1, p2, p3, p4):
    """Standard test: do segments p1-p2 and p3-p4 intersect?"""
    def counter_clockwise(a, b, c):
        return (c[1] - a[1]) * (b[0] - a[0]) > (b[1] - a[1]) * (c[0] - a[0])
    return (counter_clockwise(p1, p3, p4) != counter_clockwise(p2, p3, p4)
            and counter_clockwise(p1, p2, p3) != counter_clockwise(p1, p2, p4))


def readability(record, positions):
    """Readability measures of one drawing (edges treated as straight lines)."""
    edges = record["edges"]
    through = sum(
        any(_passes_through(positions[u], positions[v], positions[w])
            for w in record["nodes"] if w not in (u, v))
        for u, v, _ in edges
    )
    crossings = sum(
        _segments_cross(positions[a], positions[b], positions[c], positions[d])
        for i, (a, b, _) in enumerate(edges)
        for c, d, _ in edges[i + 1:]
        if len({a, b, c, d}) == 4  # edges sharing a node can't cross
    )
    # Reciprocal pairs (A->B and B->A) are skipped: Graphviz draws them as two
    # separate, slightly bent edges, so they never lie on top of each other.
    overlaps = sum(
        _edges_overlap((a, b), (c, d), positions)
        for i, (a, b, _) in enumerate(edges)
        for c, d, _ in edges[i + 1:]
        if {a, b} != {c, d}
    )
    nodes = record["nodes"]
    closest = min((math.dist(positions[p], positions[q])
                   for i, p in enumerate(nodes) for q in nodes[i + 1:]), default=0.0)
    return {"edges_through_nodes": through, "overlapping_edges": overlaps,
            "edge_crossings": crossings, "closest_nodes_inch": round(closest / 72, 2)}


def readable_layout(record, engine, graph_attr, max_seeds):
    """Return (positions, measures, seed) of the first seeded layout without
    drawing errors (no edge through a node, no overlapping edges).

    If none of the `max_seeds` seeds is error-free, the one with the fewest
    errors is returned (its measures show the remaining errors).
    """
    best, best_errors = None, None
    for seed in range(1, max_seeds + 1):
        positions = compute_positions(record, engine, {**graph_attr, "start": str(seed)})
        measures = readability(record, positions)
        errors = measures["edges_through_nodes"] + measures["overlapping_edges"]
        if errors == 0:
            return positions, measures, seed
        if best_errors is None or errors < best_errors:
            best, best_errors = (positions, measures, seed), errors
    return best

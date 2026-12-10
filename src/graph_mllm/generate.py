"""Generate graph structures and their ground truth, following VGCure.

This module only decides *what* the graph is (nodes, edges, labels).
*How* it is drawn is decided separately in render.py, so the same graph
can be rendered under different layouts and styles.

Generation follows VGCure Appendix A.1. Where the paper is silent, we
inferred the choice from the official test set (node/edge counts and task
answers of all 4,000 synthetic test graphs):

    family  VGCure rule                                   nodes
    ER      erdos_renyi_graph, p in {0.2, 0.3, 0.4}         7-15
    BA      barabasi_albert_graph, m in {2, 3}              7-15
    SFN     scale_free_graph with default parameters        7-15
    SBM     two blocks of 3-7 and 4-8 nodes, edge
            probabilities p1, p2, p3 in {0.2, 0.3, 0.4}     7-15
    star    star_graph(n) -> one centre + n leaves         8-16

Inferred from the official data:
- Graphs may be disconnected (official ER graphs have as few as 1 edge).
- Directed graphs have the same edge counts as undirected ones, so each
  edge gets one random direction (star leaves point both to and from the
  centre). Exception: SFN comes from a directed generator; its directed
  version keeps the generator's directions.
- Nodes are named E1..En in NetworkX order (the star centre is E1), and
  every edge gets a random relation name from R1..R10.
"""

import random

import networkx as nx

GRAPH_FAMILIES = ("ba", "er", "sbm", "sfn", "star")
EDGE_LABELS = [f"R{i}" for i in range(1, 11)]


def undirected_structure(family, rng):
    """Draw one undirected graph of the given family with VGCure's parameters.

    Returns (graph, parameters) where parameters records the random choices.
    For SFN, the raw directed generator output is returned (see make_graph).
    """
    seed = rng.randrange(2**31)  # NetworkX's own random draws

    if family == "er":
        n, p = rng.randint(7, 15), rng.choice([0.2, 0.3, 0.4])
        return nx.erdos_renyi_graph(n, p, seed=seed), {"n": n, "p": p}

    if family == "ba":
        n, m = rng.randint(7, 15), rng.choice([2, 3])
        return nx.barabasi_albert_graph(n, m, seed=seed), {"n": n, "m": m}

    if family == "sbm":
        sizes = [rng.randint(3, 7), rng.randint(4, 8)]
        p1, p2, p3 = (rng.choice([0.2, 0.3, 0.4]) for _ in range(3))
        graph = nx.stochastic_block_model(sizes, [[p1, p2], [p2, p3]], seed=seed)
        return nx.Graph(graph), {"sizes": sizes, "p": [[p1, p2], [p2, p3]]}

    if family == "sfn":
        n = rng.randint(7, 15)
        return nx.scale_free_graph(n, seed=seed), {"n": n}

    if family == "star":
        n = rng.randint(7, 15)
        return nx.star_graph(n), {"leaves": n}

    raise ValueError(f"Unknown graph family: {family}")


def make_graph(family, direction, rng):
    """Build one labelled graph: a nx.Graph or nx.DiGraph with nodes 'E1'..'En'
    and an edge attribute 'label' (R1..R10)."""
    graph, parameters = undirected_structure(family, rng)

    if family == "sfn":
        # scale_free_graph returns a directed multigraph with self-loops.
        # Collapse parallel edges and drop self-loops; the undirected version
        # also merges A->B and B->A into one edge.
        graph = nx.DiGraph(graph) if direction == "directed" else nx.Graph(graph)
        graph.remove_edges_from(list(nx.selfloop_edges(graph)))
    elif direction == "directed":
        # Give every undirected edge one random direction.
        directed = nx.DiGraph()
        directed.add_nodes_from(graph.nodes)
        for u, v in graph.edges:
            directed.add_edge(*((u, v) if rng.random() < 0.5 else (v, u)))
        graph = directed

    # Rename nodes 0..n-1 to E1..En and attach a random relation name per edge.
    graph = nx.relabel_nodes(graph, {node: f"E{i + 1}" for i, node in enumerate(sorted(graph))})
    for u, v in graph.edges:
        graph.edges[u, v]["label"] = rng.choice(EDGE_LABELS)
    return graph, parameters


def ground_truth(graph):
    """Everything needed to answer the understanding tasks for this graph.

    Degree is the total degree (in + out for directed graphs), and
    neighbours are out-neighbours for directed graphs, as in VGCure.
    """
    neighbors = graph.successors if graph.is_directed() else graph.neighbors
    return {
        "num_nodes": graph.number_of_nodes(),
        "num_edges": graph.number_of_edges(),
        "degrees": dict(graph.degree),
        "neighbors": {node: sorted(neighbors(node), key=_label_number) for node in graph},
        "num_components": nx.number_weakly_connected_components(graph)
        if graph.is_directed() else nx.number_connected_components(graph),
    }


def graph_record(graph_id, family, direction, seed, graph, parameters):
    """One JSON-serialisable record per graph: identity, structure and answers."""
    return {
        "graph_id": graph_id,
        "family": family,
        "direction": direction,
        "seed": seed,
        "parameters": parameters,
        "nodes": sorted(graph.nodes, key=_label_number),
        "edges": [[u, v, data["label"]] for u, v, data in graph.edges(data=True)],
        **ground_truth(graph),
    }


def generate_graphs(families, directions, graphs_per_group, seed):
    """Generate all graph records.

    Every graph gets its own random generator seeded with "<seed>_<graph_id>",
    so a graph never changes when other graphs are added or removed.
    """
    records = []
    for family in families:
        for direction in directions:
            for index in range(graphs_per_group):
                graph_id = f"{family}_{direction}_{index:04d}"
                rng = random.Random(f"{seed}_{graph_id}")
                graph, parameters = make_graph(family, direction, rng)
                records.append(graph_record(graph_id, family, direction, seed, graph, parameters))
    return records


def letter_names(record, seed):
    """Random single-letter node names (seeded per graph), drawn from all 26 letters,
    so neither the highest letter nor a run like A, B, C... reveals the node count."""
    rng = random.Random(f"{seed}_{record['graph_id']}_letters")
    letters = rng.sample([chr(code) for code in range(ord("A"), ord("Z") + 1)],
                         len(record["nodes"]))
    return dict(zip(record["nodes"], letters))


def relabel(record, names):
    """Return a copy of the record with every node renamed via `names`.

    The node order is kept, so random choices made from the node list (e.g.
    the DQ/NQ target node) pick the same underlying node after relabelling.
    """
    def rename_list(nodes):
        return sorted((names[n] for n in nodes), key=_label_number)

    return {
        **record,
        "nodes": [names[n] for n in record["nodes"]],
        "edges": [[names[u], names[v], label] for u, v, label in record["edges"]],
        "degrees": {names[n]: d for n, d in record["degrees"].items()},
        "neighbors": {names[n]: rename_list(nbrs) for n, nbrs in record["neighbors"].items()},
    }


def _label_number(node):
    """Sort key: 'E2' before 'E10'; letter names alphabetically."""
    return (0, int(node[1:])) if node[1:].isdigit() else (1, node)

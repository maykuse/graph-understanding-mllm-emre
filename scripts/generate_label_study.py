"""Draw the edge-label, arrowhead and star conditions (Section 4.5).

Usage:
    python scripts/generate_label_study.py configs/dataset_label_full_fgh.yaml
    python scripts/generate_label_study.py configs/dataset_label_full.yaml
    python scripts/generate_label_study.py configs/dataset_label_full_i.yaml
    python scripts/generate_label_study.py configs/dataset_label_n_full.yaml

Every image reuses the readable positions of condition Readable (B) from
data/generated/readability/layouts.jsonl, so it has exactly the same geometry as
Readable. Only the edge-label text, the arrowheads, the node names or one extra
unconnected node change. The reference answers (Readable, No-Edge-Labels) come
from the runs in results/readability.

Conditions:
    F  Same-Edge-Label   the same label "R" on every edge
    G  Numbered-Edges    edge labels 1..m (one per edge, shuffled)
    M  No-Arrows         directed graphs only: Readable without arrowheads
    N  Big-Arrows        directed graphs only: Readable with double-size arrowheads
    O  Hub-Last          stars only: hub named En, leaves E1..E(n-1)
    I  Isolated          stars only: Readable plus one unconnected node E(n+1)

Writes to the config's output_dir:
    images.csv    one row per image (same columns as data/generated/readability)
    tasks.jsonl   one EN question per image (same wording as for conditions A-E)
    images/<condition>/<family>_<direction>/<image_id>.png
"""

import json
import random
import shutil
import sys

import pandas as pd
from tqdm import tqdm

from graph_mllm.config import load_config
from graph_mllm.generate import relabel
from graph_mllm.paths import PROJECT_ROOT
from graph_mllm.render import render_graph
from graph_mllm.tasks import make_tasks


def load_jsonl(path):
    with open(path, encoding="utf-8") as file:
        return [json.loads(line) for line in file]


# ---------------------------------------------------------------------------
# Label variants (all seeded per graph, so reruns give identical images)
# ---------------------------------------------------------------------------

def edge_label_variant(record, kind, rng):
    """Copy of the record with new edge label text (structure unchanged)."""
    m = len(record["edges"])
    if kind == "constant":
        labels = ["R"] * m
    elif kind == "sequential_numbers":
        labels = [str(i) for i in range(1, m + 1)]
        rng.shuffle(labels)  # 1..m, but not in drawing order
    else:
        raise ValueError(kind)
    return {**record, "edges": [[u, v, label] for (u, v, _), label in zip(record["edges"], labels)]}


def node_names(record, kind, rng):
    """New node names (condition Hub-Last)."""
    n = len(record["nodes"])
    if kind == "hub_last":
        # Stars (condition O): the hub gets the last name En, the leaves E1..E(n-1) in their
        # original order. Tests the off-by-one: with leaves E2..En the last leaf label is n
        # (one too many); here it is n-1, the true edge count.
        hub = max(record["degrees"], key=record["degrees"].get)
        leaves = [node for node in record["nodes"] if node != hub]
        names = {leaf: f"E{i + 1}" for i, leaf in enumerate(leaves)}
        names[hub] = f"E{n}"
        return names
    raise ValueError(kind)


def add_isolated_node(record, positions):
    """Add one node without edges to the right of the drawing (stars, condition I)."""
    new = f"E{len(record['nodes']) + 1}"
    xs = [x for x, _ in positions.values()]
    ys = [y for _, y in positions.values()]
    positions = {**positions, new: (max(xs) + 110.0, sum(ys) / len(ys))}  # 110 pt to the right
    record = {**record, "nodes": record["nodes"] + [new], "num_nodes": record["num_nodes"] + 1,
              "degrees": {**record["degrees"], new: 0},
              "neighbors": {**record["neighbors"], new: []}}
    return record, positions


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(config_path):
    config = load_config(config_path)
    output_dir = config["output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(config["config_path"], output_dir / "config.yaml")

    # Subset: the first `graphs_per_group` graphs of every family/direction group
    # (graphs_per_group: null = all graphs).
    per_group = config["graphs_per_group"]
    graphs = [g for g in load_jsonl(config["graphs_path"])
              if per_group is None or int(g["graph_id"].rsplit("_", 1)[1]) < per_group]
    # One layout (`layout: sfdp`) or several (`layouts: [...]`).
    layouts = config.get("layouts") or [config["layout"]]
    saved = {(row["graph_id"], row["layout"]): row
             for row in load_jsonl(config["layouts_path"])}
    print(f"{len(graphs)} graphs, layouts {layouts}")

    image_rows, task_rows = [], []
    jobs = [(record, layout) for record in graphs for layout in layouts]
    for record, layout in tqdm(jobs):
        layout_row = saved[(record["graph_id"], layout)]
        base_positions = {node: tuple(xy) for node, xy in layout_row["positions"].items()}
        measures = {k: layout_row[k] for k in ("edges_through_nodes", "overlapping_edges",
                                               "edge_crossings", "closest_nodes_inch")}

        for condition, setting in config["conditions"].items():
            if setting.get("only_family") and record["family"] != setting["only_family"]:
                continue
            if setting.get("only_direction") and record["direction"] != setting["only_direction"]:
                continue

            rng = random.Random(f"{config['seed']}_{record['graph_id']}_{condition}")
            drawn, positions = record, base_positions
            if setting.get("edge_label_text"):
                drawn = edge_label_variant(drawn, setting["edge_label_text"], rng)
            if setting.get("node_names"):
                names = node_names(drawn, setting["node_names"], rng)
                drawn = relabel(drawn, names)
                positions = {names[n]: xy for n, xy in positions.items()}
            if setting.get("isolated_node"):
                drawn, positions = add_isolated_node(drawn, positions)

            style = {**config["style"],
                     "edge": {**config["style"].get("edge", {}), **setting.get("edge_attrs", {})},
                     "edge_labels": setting["edge_labels"],
                     "node_labels_visible": setting.get("node_labels_visible", True)}
            image_id = f"{condition}_{record['graph_id']}_{layout}"
            path = (output_dir / "images" / condition
                    / f"{record['family']}_{record['direction']}" / f"{image_id}.png")
            width, height = render_graph(drawn, layout, style, path, positions)

            image = {
                "image_id": image_id, "condition": condition, "graph_id": record["graph_id"],
                "family": record["family"], "direction": record["direction"], "layout": layout,
                "layout_mode": "readable", "node_labels": setting.get("node_names", "sequential"),
                "edge_labels": setting["edge_labels"],
                "num_nodes": drawn["num_nodes"], "num_edges": drawn["num_edges"], **measures,
                "image_path": path.relative_to(PROJECT_ROOT).as_posix(),
                "width": width, "height": height,
            }
            image_rows.append(image)
            # Same EN question and answer as for conditions A-E.
            en = next(t for t in make_tasks(drawn, config["seed"])
                      if t["task"] == "edge_number_query")
            task_rows.append({"query_id": f"{image_id}_edge_number_query", **image,
                              "task_short": "EN", "format": "qa", **en})

    pd.DataFrame(image_rows).to_csv(output_dir / "images.csv", index=False)
    with open(output_dir / "tasks.jsonl", "w", encoding="utf-8") as file:
        for row in task_rows:
            file.write(json.dumps(row) + "\n")
    counts = pd.DataFrame(image_rows)["condition"].value_counts().sort_index()
    print(f"{len(image_rows)} images written to {output_dir / 'images'}:\n{counts.to_string()}")


if __name__ == "__main__":
    main(sys.argv[1])

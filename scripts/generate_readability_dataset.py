"""Draw the five drawing conditions A-E (Section 4.5) for the same 1,340 graphs.

Usage:
    python scripts/generate_readability_dataset.py configs/dataset_readability.yaml

For every graph and layout engine:
  1. Geometry
     - "vgcure":   the engine's own default layout (condition Default).
     - "readable": the first seeded layout without drawing errors (layout.readable_layout);
                   computed ONCE and shared by all readable conditions (B-E).
  2. Draw every condition at its fixed positions, so B-E differ only in
     label text, and the stored readability numbers describe the image.

Writes to the config's output_dir:
    layouts.jsonl   readable positions, chosen seed and readability per graph/engine
    images.csv      one row per image: condition, graph, layout, readability, size
    images/<condition>/<family>_<direction>/<graph_id>_<layout>.png
    config.yaml     copy of the config
"""

import json
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
from tqdm import tqdm

from graph_mllm.config import load_config
from graph_mllm.generate import letter_names, relabel
from graph_mllm.layout import compute_positions, readability, readable_layout
from graph_mllm.paths import PROJECT_ROOT
from graph_mllm.render import render_graph


def load_graphs(path):
    with open(path, encoding="utf-8") as file:
        return [json.loads(line) for line in file]


def main(config_path):
    config = load_config(config_path)
    output_dir = config["output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(config["config_path"], output_dir / "config.yaml")

    graphs = load_graphs(config["graphs_path"])
    style = config["style"]
    layout_attrs = {**style["graph"], "sep": config["readable_layout"]["sep"]}

    # Positions are in points and don't depend on the resolution, so readable
    # layouts from an earlier run are reused (skips the seed search when only
    # the drawing changes, e.g. a new dpi).
    saved_layouts = {}
    if (output_dir / "layouts.jsonl").exists():
        with open(output_dir / "layouts.jsonl", encoding="utf-8") as file:
            for line in file:
                row = json.loads(line)
                saved_layouts[(row["graph_id"], row["layout"])] = row
        print(f"Reusing {len(saved_layouts)} saved readable layouts")

    def process(job):
        """All conditions of one graph in one layout engine; returns (layout_row, image_rows)."""
        record, engine = job

        # 1. Geometry, both on the same fixed-size nodes. Every image is then drawn
        #    at these exact positions, so the readability numbers describe the image.
        vgcure_positions = compute_positions(record, engine, style["graph"])  # engine default
        saved = saved_layouts.get((record["graph_id"], engine))
        if saved:
            readable_positions = {node: tuple(xy) for node, xy in saved["positions"].items()}
            readable_measures, seed = readability(record, readable_positions), saved["seed"]
        else:
            readable_positions, readable_measures, seed = readable_layout(
                record, engine, layout_attrs, config["readable_layout"]["max_seeds"])
        geometry = {
            "vgcure": (vgcure_positions, readability(record, vgcure_positions)),
            "readable": (readable_positions, readable_measures),
        }

        # 2. Draw every condition.
        letters = letter_names(record, config["seed"])
        rows = []
        for condition, setting in config["conditions"].items():
            positions, measures = geometry[setting["layout"]]
            drawn = record
            if setting["node_labels"] == "letters":
                drawn = relabel(record, letters)
                positions = {letters[n]: xy for n, xy in positions.items()}
            image_id = f"{condition}_{record['graph_id']}_{engine}"
            path = (output_dir / "images" / condition
                    / f"{record['family']}_{record['direction']}" / f"{image_id}.png")
            width, height = render_graph(drawn, engine, {**style, **setting}, path, positions)
            rows.append({
                "image_id": image_id, "condition": condition, "graph_id": record["graph_id"],
                "family": record["family"], "direction": record["direction"], "layout": engine,
                "layout_mode": setting["layout"], "node_labels": setting["node_labels"],
                "edge_labels": setting["edge_labels"],
                "num_nodes": record["num_nodes"], "num_edges": record["num_edges"],
                **measures, "image_path": path.relative_to(PROJECT_ROOT).as_posix(),
                "width": width, "height": height,
            })

        layout_row = {"graph_id": record["graph_id"], "layout": engine, "seed": seed,
                      "positions": readable_positions, **readable_measures}
        return layout_row, rows

    jobs = [(record, engine) for record in graphs for engine in config["layouts"]]
    # Graphviz runs as a separate program, so threads work on several graphs at once.
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(tqdm(pool.map(process, jobs), total=len(jobs)))

    with open(output_dir / "layouts.jsonl", "w", encoding="utf-8") as file:
        for layout_row, _ in results:
            file.write(json.dumps(layout_row) + "\n")
    images = pd.DataFrame([row for _, rows in results for row in rows])
    images.to_csv(output_dir / "images.csv", index=False)
    print(f"{len(images)} images written to {output_dir / 'images'}")


if __name__ == "__main__":
    main(sys.argv[1])

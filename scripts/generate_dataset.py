"""Generate the 1,340 graphs with their ground truth (Section 4.4).

Only graphs.jsonl is used in the thesis: every condition redraws these graphs
(generate_readability_dataset.py, generate_label_study.py). The script also draws
one test image per graph and layout in the Graphviz default style.

Usage:
    python scripts/generate_dataset.py configs/dataset_vgcure_style.yaml

Writes to the config's output_dir:
    graphs.jsonl   one line per graph: nodes, edges (+ labels), counts, degrees, neighbours
    images.csv     one row per image: graph_id, layout, image path, size
    images/        the PNGs, one folder per family and direction
    config.yaml    copy of the config used
"""

import json
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
from tqdm import tqdm

from graph_mllm.config import load_config
from graph_mllm.generate import generate_graphs
from graph_mllm.paths import PROJECT_ROOT
from graph_mllm.render import render_graph


def main(config_path):
    config = load_config(config_path)
    output_dir = config["output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(config["config_path"], output_dir / "config.yaml")

    # 1. Graph structures and ground truth.
    graphs = generate_graphs(config["families"], config["directions"],
                             config["graphs_per_group"], config["seed"])
    with open(output_dir / "graphs.jsonl", "w", encoding="utf-8") as file:
        for record in graphs:
            file.write(json.dumps(record) + "\n")
    print(f"{len(graphs)} graphs written to graphs.jsonl")

    # 2. Images: every graph in every layout.
    jobs = [(record, layout) for record in graphs for layout in config["layouts"]]

    def render(job):
        record, layout = job
        path = (output_dir / "images" / f"{record['family']}_{record['direction']}"
                / f"{record['graph_id']}_{layout}.png")
        width, height = render_graph(record, layout, config["style"], path)
        return {"image_id": f"{record['graph_id']}_{layout}", "graph_id": record["graph_id"],
                "family": record["family"], "direction": record["direction"],
                "layout": layout, "num_nodes": record["num_nodes"],
                "num_edges": record["num_edges"],
                "image_path": path.relative_to(PROJECT_ROOT).as_posix(),
                "width": width, "height": height}

    # Graphviz runs as a separate program, so threads render several images at once.
    with ThreadPoolExecutor(max_workers=8) as pool:
        rows = list(tqdm(pool.map(render, jobs), total=len(jobs)))
    pd.DataFrame(rows).to_csv(output_dir / "images.csv", index=False)
    print(f"{len(rows)} images written to {output_dir / 'images'}")


if __name__ == "__main__":
    main(sys.argv[1])

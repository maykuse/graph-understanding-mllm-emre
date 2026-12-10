"""Build an EN task file for a subset of the official VGCure test images (Official-300, Section 5.7).

Usage:
    python scripts/make_official_subset.py

Takes 30 graphs per synthetic family and direction (5 x 2 x 30 = 300 images), drawn at
random with seed 42 from the official test files, and writes them in the same task
format as the generated datasets. The prompt experiments (run_experiment.py) can then
run on official images unchanged. The official files hold the questions but no edge
lists, so answers can be scored but the listed edges cannot be audited.

Writes data/generated/vgcure_official_subset/tasks.jsonl.
"""

import json
import random

from graph_mllm.paths import PROJECT_ROOT

TASKS_DIR = PROJECT_ROOT / "data/understanding tasks"
IMAGES_DIR = PROJECT_ROOT / "data/vgcure_images"
OUT_DIR = PROJECT_ROOT / "data/generated/vgcure_official_subset"
FAMILIES = ["ba", "er", "sbm", "sfn", "star"]
PER_GROUP = 30
SEED = 42


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for family in FAMILIES:
        for direction in ["directed", "undirected"]:
            path = TASKS_DIR / f"{family}_{direction}_graphs_test.json"
            with open(path, encoding="utf-8") as file:   # JSON Lines despite the extension
                graphs = [json.loads(line) for line in file if line.strip()]
            chosen = random.Random(f"{SEED}_{family}_{direction}").sample(graphs, PER_GROUP)
            for index, graph in enumerate(chosen):
                en = graph["task"]["edge_number_query"]["qa"]
                nodes = graph["task"]["node_number_query"]["qa"]["answer"]
                image = IMAGES_DIR / f"{family}_{direction}_akg_images" / f"{graph['id']}.png"
                assert image.exists(), image
                # "_0000" suffix: select_tasks reads the graph index from the end of graph_id.
                graph_id = f"{family}_{direction}_{index:04d}"
                rows.append({
                    "query_id": f"official_{graph_id}_edge_number_query",
                    "image_id": f"official_{family}_{direction}_{graph['id']}",
                    "official_id": graph["id"], "condition": "official", "graph_id": graph_id,
                    "family": family, "direction": direction, "layout": "official",
                    "num_nodes": int(nodes), "num_edges": int(en["answer"]),
                    "image_path": image.relative_to(PROJECT_ROOT).as_posix(),
                    "task": "edge_number_query", "task_short": "EN", "format": "qa",
                    "question": en["question"], "expected": en["answer"],
                })
    with open(OUT_DIR / "tasks.jsonl", "w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row) + "\n")
    print(f"{len(rows)} official EN tasks written to {OUT_DIR / 'tasks.jsonl'}")


if __name__ == "__main__":
    main()

"""Build directedness (DC) questions for all 6,400 official VGCure test images (Table 5.3).

Usage:
    python scripts/make_official_directedness.py

Why not the official DC samples:
  - VGCure reports DC only as fact checking, and its QA samples always ask
    "Is this graph a undirected graph?" with "Yes" even for directed graphs.
  - The official prompt starts with an image description that mentions "arrowed lines"
    only for directed graphs, which gives the answer away.
We therefore ask DC exactly as in condition A (graph_mllm.tasks): the question alone,
"directed" or "undirected" chosen at random (seeded per image), and the correct answer
taken from the graph's direction.

Writes data/generated/vgcure_official_dc/tasks.jsonl.
"""

import json
import random

from graph_mllm.paths import PROJECT_ROOT

TASKS_DIR = PROJECT_ROOT / "data/understanding tasks"
IMAGES_DIR = PROJECT_ROOT / "data/vgcure_images"
OUT_DIR = PROJECT_ROOT / "data/generated/vgcure_official_dc"
SEED = 42
YES_NO = '\nThe answer should contain only "Yes" or "No", without reasoning process.'


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for path in sorted(TASKS_DIR.glob("*_graphs_test.json")):
        # "social_network_directed_graphs_test.json" -> ("social_network", "directed")
        structure, direction = path.name.removesuffix("_graphs_test.json").rsplit("_", 1)
        with open(path, encoding="utf-8") as file:   # JSON Lines despite the extension
            graphs = [json.loads(line) for line in file if line.strip()]
        for index, graph in enumerate(graphs):
            folder, filename = graph["graph_image"].rsplit("/", 2)[1:]
            image = IMAGES_DIR / f"{structure}_{folder}" / filename
            assert image.exists(), image
            # Same wording and random choice as condition A (graph_mllm.tasks.make_tasks).
            rng = random.Random(f"{SEED}_{structure}_{direction}_{graph['id']}_dc")
            asked = rng.choice(["directed", "undirected"])
            article = "an" if asked == "undirected" else "a"
            # "_0000" suffix: select_tasks reads the graph index from the end of graph_id.
            graph_id = f"{structure}_{direction}_{index:04d}"
            rows.append({
                "query_id": f"official_{graph_id}_directed_check",
                "image_id": f"official_{structure}_{direction}_{graph['id']}",
                "official_id": graph["id"], "condition": "official", "graph_id": graph_id,
                "family": structure, "direction": direction, "layout": "official",
                "num_nodes": int(graph["task"]["node_number_query"]["qa"]["answer"]),
                "num_edges": int(graph["task"]["edge_number_query"]["qa"]["answer"]),
                "image_path": image.relative_to(PROJECT_ROOT).as_posix(),
                "task": "directed_check", "task_short": "DC", "format": "qa",
                "question": f"Is this graph {article} {asked} graph?" + YES_NO,
                "expected": "Yes" if asked == direction else "No",
            })
    with open(OUT_DIR / "tasks.jsonl", "w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row) + "\n")
    yes = sum(r["expected"] == "Yes" for r in rows)
    print(f"{len(rows)} DC questions written to {OUT_DIR / 'tasks.jsonl'} ({yes} with answer Yes)")


if __name__ == "__main__":
    main()

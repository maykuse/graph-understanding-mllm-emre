"""Create the QA tasks for every image of a generated dataset.

Usage:
    python scripts/create_tasks.py configs/dataset_vgcure_style.yaml
    python scripts/create_tasks.py configs/dataset_readability.yaml

Reads the graphs (graphs.jsonl) and images.csv and writes tasks.jsonl into
the dataset folder: one line per (image, task) with question and answer.

All images of the same graph get the same questions (same DC wording, same
DQ/NQ target node). For images drawn with letter labels, node names in the
questions and answers are translated to the letters shown in the image.
"""

import json
import sys

import pandas as pd

from graph_mllm.config import load_config
from graph_mllm.generate import letter_names, relabel
from graph_mllm.tasks import make_tasks
from graph_mllm.vgcure import TASK_ABBREVIATIONS


def main(config_path):
    config = load_config(config_path)
    dataset_dir = config["output_dir"]
    graphs_path = config.get("graphs_path", dataset_dir / "graphs.jsonl")

    graphs = {}
    with open(graphs_path, encoding="utf-8") as file:
        for line in file:
            record = json.loads(line)
            graphs[record["graph_id"]] = record
    images = pd.read_csv(dataset_dir / "images.csv")

    count = 0
    with open(dataset_dir / "tasks.jsonl", "w", encoding="utf-8") as file:
        for image in images.to_dict("records"):
            record = graphs[image["graph_id"]]
            if image.get("node_labels") == "letters":
                record = relabel(record, letter_names(record, config["seed"]))
            for task in make_tasks(record, config["seed"]):
                row = {
                    "query_id": f"{image['image_id']}_{task['task']}",
                    **image,
                    "task_short": TASK_ABBREVIATIONS[task["task"]],
                    "format": "qa",
                    **task,
                }
                file.write(json.dumps(row) + "\n")
                count += 1
    print(f"{count} tasks for {len(images)} images written to {dataset_dir / 'tasks.jsonl'}")


if __name__ == "__main__":
    main(sys.argv[1])

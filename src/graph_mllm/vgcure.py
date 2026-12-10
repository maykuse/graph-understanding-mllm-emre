"""Load the official VGCure understanding test set and build the prompts.

The VGCure repository ships one file per graph structure and direction,
e.g. `ba_directed_graphs_test.json`. Despite the extension, each file is
JSON Lines: one line = one graph image with 5 tasks, and every task has
three samples:

    qa      question + correct answer
    fc_sup  a true claim  (label "True")
    fc_ref  a false claim (label "False")

This module flattens that into one "request" per (image, task, sample):
everything needed to query a model and later score the answer.

Prompts are copied word for word from the official evaluation script
(VGCure/scripts/eval_benchmark_qwen2vl.py), so our numbers are comparable
to the paper's Tables 3 and 4.
"""

import json
import random

# Short task names used in the paper's tables.
TASK_ABBREVIATIONS = {
    "node_number_query": "NNu",
    "edge_number_query": "EN",
    "directed_check": "DC",
    "degree_query": "DQ",
    "neighbor_query": "NQ",
}

# Official prompt prefixes (verbatim). The directed and undirected
# descriptions differ slightly ("arrowed lines", "being" vs "indicating").
_DIRECTED_DESCRIPTION = (
    "The given image shows a graph where circles represent nodes, with the content "
    "inside indicating the node names. The arrowed lines connecting two nodes represent "
    "edges, and the content in the middle of the edges indicates the edge names. "
)
_UNDIRECTED_DESCRIPTION = (
    "The given image shows a graph where circles represent nodes, with the content "
    "inside being the node names. The lines connecting two nodes represent edges, and "
    "the content in the middle of the edges represents the edge names. "
)
PROMPT_PREFIXES = {
    ("directed", "qa"): _DIRECTED_DESCRIPTION
    + "Answer the given questions based on the graph in the image.\nQuestion: ",
    ("directed", "fc"): _DIRECTED_DESCRIPTION
    + "Verify the truth of the given claim against the graph in the image.\nClaim: ",
    ("undirected", "qa"): _UNDIRECTED_DESCRIPTION
    + "Answer the given questions based on the graph in the image.\nQuestion: ",
    ("undirected", "fc"): _UNDIRECTED_DESCRIPTION
    + "Verify the truth of the given claim against the graph in the image.\nClaim: ",
}


def build_prompt(direction, sample_format, sample):
    """Official prompt: description + instruction + question/claim + newline.

    The question/claim text from the JSON already ends with the answer-format
    instruction ("Please provide the answer directly ..."), exactly as in the paper.
    """
    if sample_format == "qa":
        return PROMPT_PREFIXES[(direction, "qa")] + sample["question"] + "\n"
    return PROMPT_PREFIXES[(direction, "fc")] + sample["claim"] + "\n"


def image_path(images_dir, graph_image):
    """Map the JSON image path to our local folder layout.

    JSON:  "ba/directed_akg_images/3.png"
    Local: images_dir / "ba_directed_akg_images" / "3.png"
    """
    structure, folder, filename = graph_image.rsplit("/", 2)
    return images_dir / f"{structure}_{folder}" / filename


def load_graphs(tasks_dir, num_graphs=None, seed=42):
    """Read all test files. Returns one dict per graph image.

    num_graphs: if set, draw this many graphs at random (seeded) from all
    6,400; if None, use the full test set.
    """
    graphs = []
    for path in sorted(tasks_dir.glob("*_graphs_test.json")):
        # "social_network_directed_graphs_test.json" -> ("social_network", "directed")
        structure, direction = path.name.removesuffix("_graphs_test.json").rsplit("_", 1)
        with open(path, encoding="utf-8") as file:
            for line in file:
                graph = json.loads(line)
                graph["structure"] = structure
                graph["direction"] = direction
                graphs.append(graph)

    if num_graphs is not None:
        graphs = random.Random(seed).sample(graphs, num_graphs)
    return graphs


def build_requests(graphs, images_dir, qa_tasks, fc_tasks):
    """Flatten graphs into one request per (graph, task, sample format).

    qa_tasks / fc_tasks: which tasks get a QA sample and which get the two
    fact-checking samples. The paper reports QA for NNu, EN, DQ, NQ (Table 3)
    and FC for all five tasks including DC (Table 4).
    """
    requests = []
    for graph in graphs:
        for task, samples in graph["task"].items():
            formats = (["qa"] if task in qa_tasks else []) + (
                ["fc_sup", "fc_ref"] if task in fc_tasks else []
            )
            for sample_format in formats:
                sample = samples[sample_format]
                is_qa = sample_format == "qa"
                requests.append({
                    "query_id": f"{graph['structure']}_{graph['direction']}_{graph['id']}"
                                f"_{task}_{sample_format}",
                    "structure": graph["structure"],
                    "direction": graph["direction"],
                    "graph_id": graph["id"],
                    "graph_image": graph["graph_image"],
                    "image_path": str(image_path(images_dir, graph["graph_image"])),
                    "task": task,
                    "task_short": TASK_ABBREVIATIONS[task],
                    "format": sample_format,
                    "prompt": build_prompt(graph["direction"], sample_format, sample),
                    "expected": sample["answer"] if is_qa else sample["label"],
                })
    return requests

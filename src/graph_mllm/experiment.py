"""Which questions an experiment asks, and with which prompt.

Shared by run_experiment.py (to query them) and evaluate_experiment.py (to
check that every planned question has an answer).
"""

import pandas as pd

from graph_mllm.vgcure import build_prompt


def select_tasks(tasks, subset):
    """Keep the first `graphs_per_group` graphs of every family/direction group,
    and only the listed conditions, layouts, tasks, directions and families (missing keys = keep all)."""
    graph_index = tasks["graph_id"].str.rsplit("_", n=1).str[1].astype(int)
    keep = pd.Series(True, index=tasks.index)
    if subset.get("graphs_per_group") is not None:
        keep &= graph_index < subset["graphs_per_group"]
    for column in ("condition", "layout", "task", "direction"):
        if subset.get(column + "s"):
            keep &= tasks[column].isin(subset[column + "s"])
    if subset.get("families"):
        keep &= tasks["family"].isin(subset["families"])
    return tasks[keep]


# Prompts of Sections 5.5-5.7. Each asks for a final line "Answer: <number>"; the
# evaluation scores the number after the last "Answer:" (config key answer_marker).

# Edge list (Section 5.5): the model writes its reading before it counts, so reading
# errors (missed / invented edges) can be separated from counting errors.
EDGE_LIST_PROMPT = (
    "List every edge in this graph, one per line, in the form (node, node), using the node "
    "labels shown in the image. For an arrow, write (start node, end node). "
    "After the list, write the number of edges in your list on a final line in the form "
    '"Answer: <number>".'
)

# Numbered single pass and label-anchored list (Section 5.7), built from the reasoning-trace
# analysis (analyze_reasoning.py). In reasoning traces, long traces, node-by-node walking and per-node verification loops
# went with wrong answers (same graph size). NUMBERED_PASS asks for one pass, edge by
# edge, numbered, with no rechecking; the numbering also avoids reading the count off
# the node labels (the off-by-one on stars). LABEL_LIST uses the edge labels as anchors:
# every edge carries exactly one label, so finding every label finds every edge.
NUMBERED_PASS_PROMPT = (
    "Go through the drawing once, edge by edge, and write each line or arrow exactly once. "
    "Do not go node by node. Write each edge as a numbered line in the form "
    "\"k. (node, node)\", using the node labels shown in the image; for an arrow, write "
    "(start node, end node). Do not recheck or recount. "
    'Then write the number of your last line on a final line in the form "Answer: <number>".'
)
# Topology prompt (Section 5.7): can the model be guided to use the structure of the graph? The prompt asks it to
# name the structure first and, for a star, to use that a star with n nodes has n - 1 edges.
TOPOLOGY_PROMPT = (
    "First, describe the structure of this graph in one sentence. If the graph is a star, i.e. "
    "one central node is connected to every other node and there are no other edges, use this "
    "structure: a star with n nodes has exactly n - 1 edges, one for each node other than the "
    "center. In that case, count the nodes, write \"Nodes: <number>\", and subtract one. "
    "Otherwise, count the edges directly. "
    'Then write the number of edges on a final line in the form "Answer: <number>".'
)
LABEL_LIST_PROMPT = (
    "Every edge in this graph carries exactly one edge label (the same label text can appear "
    "on several edges). Find every edge label in the image, and for each one write the edge it "
    "sits on as a numbered line in the form \"k. label: (node, node)\"; for an arrow, write "
    "(start node, end node). "
    'Then write the number of your last line on a final line in the form "Answer: <number>".'
)


def make_prompt(row, prompt_style):
    """question_only: the plain question, i.e. the VGCure question alone (used in all conditions).
    vgcure: with the official graph description in front (reveals directedness).
    edge_list: list first, then count (Section 5.5).
    numbered_pass / label_list / topology: the prompts of Section 5.7."""
    if prompt_style == "question_only":
        return row["question"]
    if prompt_style == "vgcure":
        return build_prompt(row["direction"], "qa", {"question": row["question"]})
    if prompt_style == "edge_list":
        return EDGE_LIST_PROMPT
    if prompt_style == "numbered_pass":
        return NUMBERED_PASS_PROMPT
    if prompt_style == "label_list":
        return LABEL_LIST_PROMPT
    if prompt_style == "topology":
        return TOPOLOGY_PROMPT
    raise ValueError(f"Unknown prompt style: {prompt_style}")


def planned_tasks(config):
    """All questions the experiment config asks for, with their prompts."""
    tasks = pd.read_json(config["dataset_dir"] / "tasks.jsonl", lines=True,
                         dtype={"expected": str})
    tasks = select_tasks(tasks, config.get("subset", {})).copy()
    tasks["prompt"] = [make_prompt(row, config["prompt"]) for row in tasks.to_dict("records")]
    return tasks

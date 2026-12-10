"""Turn a graph record into the five VGCure understanding questions (QA format).

The question texts are copied from the official VGCure test files, so a
model sees exactly the same wording as in the benchmark. The correct
answers come from the saved ground truth (graphs.jsonl).

    NNu  How many nodes?           answer: "11"
    EN   How many edges?           answer: "18"
    DC   Is this graph a(n) X graph?  answer: "Yes" / "No"
    DQ   Degree of node v?         answer: "4"   (total degree, as in VGCure)
    NQ   (Out-)neighbours of v?    answer: "[E3, E5]"

Two choices VGCure leaves open:
- DC: the official files always ask "Is this graph a undirected graph?"
  (and their labels are wrong for directed graphs; the paper reports DC only
  as fact checking). We ask about "directed" or
  "undirected" at random, so "Yes" and "No" are equally likely answers.
- DQ/NQ target node: a random node; for NQ only nodes that have at least
  one (out-)neighbour, because VGCure skips samples without an answer.
  A graph without edges therefore gets no NQ question.
"""

import random

_DIRECT = "\nPlease provide the answer directly without the reasoning process."
_YES_NO = '\nThe answer should contain only "Yes" or "No", without reasoning process.'
_LIST = (" and present your answer in the LIST format: [Entity1, Entity2, ...].")
_LIST_UNDIRECTED = _LIST + ' If no neighbor exists, please answer "None".'


def make_tasks(record, seed):
    """Return the QA tasks for one graph as a list of dicts.

    The random choices (DC wording, target nodes) are seeded per graph, so
    every layout of the same graph gets the same questions.
    """
    rng = random.Random(f"{seed}_{record['graph_id']}_tasks")
    directed = record["direction"] == "directed"
    tasks = [
        {"task": "node_number_query", "target_node": None,
         "question": "How many nodes are there in this graph?" + _DIRECT,
         "expected": str(record["num_nodes"])},
        {"task": "edge_number_query", "target_node": None,
         "question": "How many edges are there in this graph?" + _DIRECT,
         "expected": str(record["num_edges"])},
    ]

    # DC: ask about one of the two directions at random.
    asked = rng.choice(["directed", "undirected"])
    article = "an" if asked == "undirected" else "a"
    tasks.append({"task": "directed_check", "target_node": None,
                  "question": f"Is this graph {article} {asked} graph?" + _YES_NO,
                  "expected": "Yes" if asked == record["direction"] else "No"})

    # DQ: any node (degree 0 is a valid answer).
    node = rng.choice(record["nodes"])
    tasks.append({"task": "degree_query", "target_node": node,
                  "question": f"What is the degree of {node} in this graph?" + _DIRECT,
                  "expected": str(record["degrees"][node])})

    # NQ: only nodes with at least one (out-)neighbour.
    candidates = [n for n in record["nodes"] if record["neighbors"][n]]
    if candidates:
        node = rng.choice(candidates)
        relation, suffix = ("out-neighbors", _LIST) if directed else ("neighbors", _LIST_UNDIRECTED)
        tasks.append({"task": "neighbor_query", "target_node": node,
                      "question": f"Which nodes are {relation} of {node} in this graph?"
                                  "\nPlease provide the answer directly without the reasoning "
                                  "process" + suffix,
                      "expected": "[" + ", ".join(record["neighbors"][node]) + "]"})
    return tasks

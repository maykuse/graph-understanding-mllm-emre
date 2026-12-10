"""Score the answers of a generated-dataset experiment and build the result tables.

Usage:
    python scripts/evaluate_experiment.py configs/exp_readability_B_en.yaml

Steps:
  0. Coverage: compare the answers with the questions the config planned.
     Unanswered questions (e.g. still failing because of server errors) are
     listed in missing.csv and a warning is printed, because missing
     questions are often not random (they can cluster on certain graphs).
  1. Load the model answers (responses.jsonl) and keep one successful answer
     per question.
  2. Score every answer with the ported official VGCure metrics
     (vgcure_metrics.score_row), so numbers are comparable to the benchmark.
  3. For the counting tasks (NNu, EN, DQ) add how far off the answer is:
        signed error = predicted - correct   (> 0 overcount, < 0 undercount)
        absolute error = |signed error|,  MAE = mean absolute error
  4. Write tables: overall, and split by layout, graph family, direction and
     edge-count range (VGCure's ranges <10, 10-20, >20), plus a layout
     consistency table (does the same graph get the same verdict in every layout?).

Output (in the config's output_dir):
    missing.csv                   planned questions without a successful answer
    table_coverage.csv            per task: planned, answered, missing
    scored_responses.csv          every answer with parsed value, score, error
    table_by_task.csv             one row per task
    table_by_task_<split>.csv     one row per task and layout / family / ...
    table_layout_consistency.csv  per task: graphs right in 3/3, 2/3, 1/3, 0/3 layouts
"""

import re
import sys

import pandas as pd

from graph_mllm.config import load_config
from graph_mllm.experiment import planned_tasks
from graph_mllm.vgcure_metrics import _f1, score_row

COUNT_TASKS = ["node_number_query", "edge_number_query", "degree_query"]
TASK_ORDER = ["NNu", "EN", "DC", "DQ", "NQ"]


# ---------------------------------------------------------------------------
# 0. Coverage
# ---------------------------------------------------------------------------

def check_coverage(config, answered_ids, output_dir):
    """Write missing.csv and table_coverage.csv; return the coverage table."""
    planned = planned_tasks(config)
    planned["answered"] = planned["query_id"].isin(answered_ids)
    missing = planned[~planned["answered"]]
    missing[["query_id", "image_id", "graph_id", "family", "direction", "layout", "task"]] \
        .to_csv(output_dir / "missing.csv", index=False)

    coverage = (planned.groupby("task_short")["answered"]
                .agg(planned="size", answered="sum").reset_index())
    coverage["missing"] = coverage["planned"] - coverage["answered"]
    coverage.to_csv(output_dir / "table_coverage.csv", index=False)

    if len(missing):
        print(f"WARNING: {len(missing)} of {len(planned)} planned questions have no answer "
              f"(on {missing['graph_id'].nunique()} graphs: "
              f"{', '.join(sorted(missing['graph_id'].unique()))}). See missing.csv.")
    else:
        print(f"Coverage complete: all {len(planned)} planned questions answered.")
    return coverage


# ---------------------------------------------------------------------------
# 1-3. Load, score and add counting errors
# ---------------------------------------------------------------------------

def final_answer(text, marker):
    """Part of a long answer that holds the final number.

    Removes an inline reasoning block (<think>...</think>, if the server returns
    one in the answer) and, if `marker` is set (e.g. "Answer:"), keeps only the
    text after its last occurrence. The full text stays in `full_response`.
    """
    if not isinstance(text, str):
        return text
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    if marker and marker in text:
        text = text.rsplit(marker, 1)[1]
        number = re.search(r"\d+", text)  # "Answer: **12**." -> "12"
        text = number.group(0) if number else text
    return text.strip()


def load_answers(output_dir, answer_marker=None):
    """One successful answer per question (the latest one if it was retried)."""
    # Answers are read as text: if every answer is a plain number, pandas would
    # otherwise turn the column into numbers and the parser would see no text.
    responses = pd.read_json(output_dir / "responses.jsonl", lines=True,
                             dtype={"expected": str, "raw_response": str})
    failed = responses["error"].notna().sum()
    responses = responses[responses["error"].isna()].drop_duplicates("query_id", keep="last")
    print(f"{len(responses)} answers to score ({failed} failed attempts ignored)")
    responses["full_response"] = responses["raw_response"]
    responses["raw_response"] = [final_answer(text, answer_marker)
                                 for text in responses["raw_response"]]
    return responses


def score_answers(responses):
    """Add the official VGCure scores and our counting-error columns."""
    scores = pd.DataFrame([score_row(row) for _, row in responses.iterrows()],
                          index=responses.index)
    scored = pd.concat([responses.drop(columns=["prompt"]), scores], axis=1)

    # NQ-only columns are missing if the run had no NQ questions.
    for column in ["nq_precision", "nq_recall", "hits_at_1", "nq_precision_fixed",
                   "nq_recall_fixed"]:
        if column not in scored:
            scored[column] = float("nan")

    # Counting errors, only where a number could be parsed.
    is_count = scored["task"].isin(COUNT_TASKS) & scored["parse_ok"]
    scored["signed_error"] = float("nan")
    scored.loc[is_count, "signed_error"] = (pd.to_numeric(scored.loc[is_count, "parsed"])
                                            - pd.to_numeric(scored.loc[is_count, "expected"]))
    scored["abs_error"] = scored["signed_error"].abs()

    # VGCure's edge-count ranges (paper Fig. 14), used for the complexity analysis.
    scored["edge_range"] = pd.cut(scored["num_edges"], bins=[-1, 9, 20, 1000],
                                  labels=["<10", "10-20", ">20"])
    return scored


# ---------------------------------------------------------------------------
# 4. Tables
# ---------------------------------------------------------------------------

def metrics(group):
    """All metrics for one group of answers to the same task."""
    result = {
        "samples": len(group),
        "accuracy": group["correct"].mean() * 100,        # NQ: exact set match
        "mae": group["abs_error"].mean(),                  # counting tasks only
        "signed_error": group["signed_error"].mean(),
        "overcount_pct": (group["signed_error"] > 0).mean() * 100,
        "undercount_pct": (group["signed_error"] < 0).mean() * 100,
        "nq_f1_official": float("nan"),                    # paper-comparable (has a bug)
        "nq_hits_at_1": float("nan"),
        "nq_f1_fixed": float("nan"),                       # corrected set-based F1
        "parse_ok": group["parse_ok"].mean() * 100,
    }
    if group["nq_precision"].notna().all():  # NQ rows
        result["nq_f1_official"] = _f1(group["nq_precision"].mean(),
                                       group["nq_recall"].mean()) * 100
        result["nq_hits_at_1"] = group["hits_at_1"].mean() * 100
        result["nq_f1_fixed"] = _f1(group["nq_precision_fixed"].mean(),
                                    group["nq_recall_fixed"].mean()) * 100
    if group["task"].iloc[0] not in COUNT_TASKS:  # errors only make sense for counts
        for key in ["mae", "signed_error", "overcount_pct", "undercount_pct"]:
            result[key] = float("nan")
    return pd.Series(result)


def table(scored, by=()):
    """Metrics per task, optionally split by extra columns (e.g. layout)."""
    result = (scored.groupby(["task_short", *by], observed=True)
              .apply(metrics, include_groups=False).reset_index())
    result["task_short"] = pd.Categorical(result["task_short"], TASK_ORDER, ordered=True)
    return result.sort_values(["task_short", *by]).round(2)


def layout_consistency(scored):
    """For each task: in how many layouts is the same graph answered correctly?

    A graph counted under "1/3" or "2/3" got different verdicts depending only
    on the drawing, since the graph and question are identical across layouts.
    """
    per_graph = (scored.groupby(["task_short", "graph_id"])["correct"]
                 .agg(["sum", "count"]).reset_index())
    per_graph = per_graph[per_graph["count"] == per_graph["count"].max()]  # all layouts answered
    counts = pd.crosstab(per_graph["task_short"], per_graph["sum"].astype(int))
    counts.columns = [f"{c}/{per_graph['count'].max()} layouts correct" for c in counts.columns]
    counts["mixed_pct"] = ((per_graph["sum"] > 0) & (per_graph["sum"] < per_graph["count"])) \
        .groupby(per_graph["task_short"]).mean().round(3) * 100
    return counts.reindex([t for t in TASK_ORDER if t in counts.index]).reset_index()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(config_path):
    config = load_config(config_path)
    output_dir = config["output_dir"]
    answers = load_answers(output_dir, config.get("answer_marker"))
    check_coverage(config, set(answers["query_id"]), output_dir)
    scored = score_answers(answers)
    scored.to_csv(output_dir / "scored_responses.csv", index=False)

    tables = {
        "table_by_task.csv": table(scored),
        "table_by_task_condition.csv": table(scored, ["condition"]),
        "table_by_task_condition_family_direction.csv":
            table(scored, ["condition", "family", "direction"]),
        "table_by_task_layout.csv": table(scored, ["layout"]),
        "table_by_task_family.csv": table(scored, ["family"]),
        "table_by_task_direction.csv": table(scored, ["direction"]),
        "table_by_task_edge_range.csv": table(scored, ["edge_range"]),
        "table_by_task_family_layout.csv": table(scored, ["family", "layout"]),
        "table_layout_consistency.csv": layout_consistency(scored),
    }
    for name, frame in tables.items():
        frame.to_csv(output_dir / name, index=False)

    # Short console overview; the CSVs hold everything.
    main_columns = ["task_short", "samples", "accuracy", "mae", "signed_error",
                    "nq_f1_official", "nq_hits_at_1", "nq_f1_fixed", "parse_ok"]
    print(tables["table_by_task.csv"][main_columns].to_string(index=False))
    print("\nAccuracy by layout:")
    print(tables["table_by_task_layout.csv"].pivot(index="task_short", columns="layout",
                                                     values="accuracy").to_string())
    print("\nAccuracy by family:")
    print(tables["table_by_task_family.csv"].pivot(index="task_short", columns="family",
                                                     values="accuracy").to_string())
    print("\nLayout consistency:")
    print(tables["table_layout_consistency.csv"].to_string(index=False))
    print(f"\nTables written to {output_dir}")


if __name__ == "__main__":
    main(sys.argv[1])

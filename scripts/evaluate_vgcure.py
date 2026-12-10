"""Step 2 of the VGCure replication: score the saved answers.

Usage:
    python scripts/evaluate_vgcure.py configs/vgcure_qwen38_full.yaml

Reads responses.jsonl from the config's output_dir and writes:
    scored_responses.csv     every answer with its parsed value and score
    table_qa.csv             paper Table 3 format (QA: NNu, EN, DQ acc; NQ F1, Hits@1)
    table_fc.csv             paper Table 4 format (FC: accuracy and macro F1 per task)
    table_qa_by_structure.csv, table_fc_by_structure.csv   per graph structure (paper Fig. 2)
"""

import sys

import pandas as pd

from graph_mllm.config import load_config
from graph_mllm.vgcure_metrics import score_row, summarize


def main(config_path):
    output_dir = load_config(config_path)["output_dir"]
    # Answers are read as text (an all-number column would otherwise become numeric).
    responses = pd.read_json(output_dir / "responses.jsonl", lines=True,
                             dtype={"expected": str, "raw_response": str})

    # Keep only successful answers; if a request was retried, use its latest answer.
    failed = responses["error"].notna().sum()
    responses = responses[responses["error"].isna()].drop_duplicates("query_id", keep="last")
    print(f"{len(responses)} answers to score ({failed} failed attempts ignored)")

    # Score every answer, then aggregate.
    scores = pd.DataFrame([score_row(row) for _, row in responses.iterrows()],
                          index=responses.index)
    scored = pd.concat([responses.drop(columns=["prompt"]), scores], axis=1)
    scored.to_csv(output_dir / "scored_responses.csv", index=False)

    qa, fc = summarize(scored)
    qa.to_csv(output_dir / "table_qa.csv", index=False)
    fc.to_csv(output_dir / "table_fc.csv", index=False)

    qa_by, fc_by = summarize(scored, by=["structure"])
    qa_by.to_csv(output_dir / "table_qa_by_structure.csv", index=False)
    fc_by.to_csv(output_dir / "table_fc_by_structure.csv", index=False)

    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print("\nQA (paper Table 3):\n", qa.to_string(index=False))
        print("\nFC (paper Table 4):\n", fc.to_string(index=False))
    print(f"\nTables written to {output_dir}")


if __name__ == "__main__":
    main(sys.argv[1])

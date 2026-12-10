"""Copy answers from a subset run into a full-sample run, so they are not queried twice.

Usage:
    python scripts/reuse_subset_answers.py results/followup/fu10_prompt_numbered_pass configs/fu18_full_numbered_pass.yaml

An answer is reused only if all of these hold:
  - the full run plans a question with the same query_id,
  - the image file is byte-identical (MD5) to the one the subset run used,
  - the prompt text is identical, and the answer has no error.
Reused records get a "reused_from" field, so they can always be told apart from new ones.
Run this once, before the full run starts; it never overwrites existing answers.
"""

import hashlib
import json
import sys
from pathlib import Path

from graph_mllm.config import load_config
from graph_mllm.experiment import planned_tasks
from graph_mllm.paths import PROJECT_ROOT


def md5(path):
    path = Path(path)
    path = path if path.is_absolute() else PROJECT_ROOT / path
    return hashlib.md5(path.read_bytes()).hexdigest()


def main(source_dir, target_config):
    source_dir = Path(source_dir)
    config = load_config(target_config)
    planned = {row["query_id"]: row for row in planned_tasks(config).to_dict("records")}

    target = config["output_dir"] / "responses.jsonl"
    target.parent.mkdir(parents=True, exist_ok=True)
    existing = set()
    if target.exists():
        existing = {json.loads(line)["query_id"] for line in open(target, encoding="utf-8")}

    reused, skipped = [], {"not planned": 0, "error": 0, "image differs": 0,
                           "prompt differs": 0, "already present": 0}
    for line in open(source_dir / "responses.jsonl", encoding="utf-8"):
        record = json.loads(line)
        plan = planned.get(record["query_id"])
        if plan is None:
            skipped["not planned"] += 1
        elif record.get("error") is not None:
            skipped["error"] += 1
        elif record["query_id"] in existing:
            skipped["already present"] += 1
        elif md5(record["image_path"]) != md5(plan["image_path"]):
            skipped["image differs"] += 1
        elif record["prompt"] != plan["prompt"]:
            skipped["prompt differs"] += 1
        else:
            # Keep the answer, but describe the image as the full run sees it.
            reused.append({**record, "image_path": plan["image_path"],
                           "reused_from": source_dir.name})
            existing.add(record["query_id"])

    with open(target, "a", encoding="utf-8") as file:
        for record in reused:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"{len(reused)} answers reused from {source_dir.name} into {target} "
          f"({len(planned)} planned). Skipped: {skipped}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])

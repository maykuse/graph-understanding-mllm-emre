"""Run several experiments one after another, each until every question is answered.

Usage:
    python scripts/run_queue.py configs/a.yaml configs/b.yaml ...

For each config in order:
  - run a pass (run_experiment.py logic: only unanswered questions are sent),
  - if some requests still failed (e.g. Morpheus 502 errors), wait and retry,
  - move on only when all planned questions have an answer, or after
    MAX_PASSES passes (then the queue continues and the gap is reported).

Running experiments in sequence instead of in parallel gives the same total
throughput on a shared server, but each experiment finishes completely, in
priority order. Safe to stop and restart: finished answers are never resent.
"""

import sys
import time
from datetime import datetime

from graph_mllm.config import load_config
from graph_mllm.experiment import planned_tasks
from graph_mllm.query import load_finished_ids

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
import run_experiment  # noqa: E402  (sibling script)

MAX_PASSES = 40
WAIT_SECONDS = 180  # pause between passes, so short server outages can pass


def missing_count(config_path):
    config = load_config(config_path)
    planned = set(planned_tasks(config)["query_id"])
    finished = load_finished_ids(config["output_dir"] / "responses.jsonl")
    return len(planned - finished), len(planned)


def log(message):
    print(f"[{datetime.now():%Y-%m-%d %H:%M}] {message}", flush=True)


def main(config_paths):
    for config_path in config_paths:
        log(f"=== {config_path} ===")
        for attempt in range(1, MAX_PASSES + 1):
            missing, total = missing_count(config_path)
            if missing == 0:
                log(f"complete: {total}/{total} answered")
                break
            log(f"pass {attempt}: {total - missing}/{total} answered, querying {missing}")
            run_experiment.main(config_path)
            if missing_count(config_path)[0] > 0:
                time.sleep(WAIT_SECONDS)
        else:
            missing, total = missing_count(config_path)
            log(f"gave up after {MAX_PASSES} passes: {missing}/{total} still unanswered")
    log("queue finished")


if __name__ == "__main__":
    main(sys.argv[1:])

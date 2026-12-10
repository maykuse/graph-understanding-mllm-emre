"""Query a model on (a subset of) a generated dataset's tasks.

Usage:
    python scripts/run_experiment.py configs/exp_readability_B_en.yaml
    python scripts/run_experiment.py configs/exp_readability_A_en.yaml --limit 20 --concurrency 1

Options (override the config, for quick tests):
    --limit N         query only N of the unanswered questions, then stop
    --concurrency N   number of parallel requests (config: run.concurrency)

Resumable: stop any time with Ctrl+C and run the same command again; questions
that already have an answer are skipped, failed ones are retried.

Takes the questions selected by the config (graph_mllm.experiment), adds the
prompt and queries the model. Writes to the config's output_dir:
    responses.jsonl   one line per request (resumable, like run_vgcure.py)
    config.yaml       copy of the config used
"""

import argparse
import asyncio
import os
import shutil

from graph_mllm.config import load_config
from graph_mllm.experiment import planned_tasks
from graph_mllm.paths import PROJECT_ROOT, load_environment
from graph_mllm.query import run_queries


def main(config_path, limit=None, concurrency=None):
    config = load_config(config_path)
    run_settings = dict(config["run"])
    if concurrency is not None:
        run_settings["concurrency"] = concurrency
    load_environment()

    tasks = planned_tasks(config)
    tasks["image_path"] = [str(PROJECT_ROOT / path) for path in tasks["image_path"]]
    print(f"{tasks['image_id'].nunique()} images, {len(tasks)} requests")

    output_dir = config["output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(config["config_path"], output_dir / "config.yaml")

    model = config["model"]
    asyncio.run(run_queries(
        tasks.to_dict("records"),
        output_path=output_dir / "responses.jsonl",
        model=model["name"],
        api_key=os.environ[model["api_key_env"]],
        base_url=os.environ[model["base_url_env"]],
        inference=config["inference"],
        limit=limit,
        **run_settings,
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Query a model on an experiment config.")
    parser.add_argument("config", help="path to the experiment YAML")
    parser.add_argument("--limit", type=int, help="query only N unanswered questions")
    parser.add_argument("--concurrency", type=int, help="parallel requests (overrides config)")
    args = parser.parse_args()
    main(args.config, args.limit, args.concurrency)

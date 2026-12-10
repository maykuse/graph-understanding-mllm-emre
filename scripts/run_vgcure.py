"""Step 1 of the VGCure replication: query the model on the VGCure test set.

Usage (terminal or PyCharm run configuration with this parameter):
    python scripts/run_vgcure.py configs/vgcure_qwen38_full.yaml
    python scripts/run_vgcure.py configs/vgcure_qwen38_full.yaml --limit 20 --concurrency 1

Options --limit and --concurrency work as in run_experiment.py. Resumable: stop
with Ctrl+C and rerun the same command; answered questions are skipped.

Writes to the config's output_dir:
    responses.jsonl   one line per request (prompt, raw answer, tokens, errors)
    config.yaml       copy of the config used, for reproducibility
"""

import argparse
import asyncio
import os
import shutil
import sys

from graph_mllm.config import load_config
from graph_mllm.paths import load_environment
from graph_mllm.query import run_queries
from graph_mllm.vgcure import build_requests, load_graphs


def main(config_path, limit=None, concurrency=None):
    config = load_config(config_path)
    load_environment()
    run_settings = dict(config["run"])
    if concurrency is not None:
        run_settings["concurrency"] = concurrency

    # 1. Build the list of requests from the official test files.
    graphs = load_graphs(config["data"]["tasks_dir"], config["data"]["num_graphs"],
                         config["data"]["sample_seed"])
    requests = build_requests(graphs, config["data"]["images_dir"],
                              config["qa_tasks"], config["fc_tasks"])
    print(f"{len(graphs)} graphs -> {len(requests)} requests")

    # Fail early if any image is missing, instead of halfway through the run.
    missing = [r["image_path"] for r in requests if not os.path.exists(r["image_path"])]
    if missing:
        sys.exit(f"{len(missing)} images missing, e.g. {missing[0]}")

    # 2. Save a copy of the config next to the results.
    output_dir = config["output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(config["config_path"], output_dir / "config.yaml")

    # 3. Query the model (resumes automatically if responses.jsonl exists).
    model = config["model"]
    asyncio.run(run_queries(
        requests,
        output_path=output_dir / "responses.jsonl",
        model=model["name"],
        api_key=os.environ[model["api_key_env"]],
        base_url=os.environ[model["base_url_env"]],
        inference=config["inference"],
        limit=limit,
        **run_settings,
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Query the model on the VGCure test set.")
    parser.add_argument("config", help="path to the VGCure YAML")
    parser.add_argument("--limit", type=int, help="query only N unanswered questions")
    parser.add_argument("--concurrency", type=int, help="parallel requests (overrides config)")
    args = parser.parse_args()
    main(args.config, args.limit, args.concurrency)

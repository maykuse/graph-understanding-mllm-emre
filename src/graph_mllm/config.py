"""Read an experiment or dataset config (YAML) and make its paths absolute."""

from pathlib import Path

import yaml

from graph_mllm.paths import PROJECT_ROOT

# Config keys that hold paths; they are written relative to the project root.
PATH_KEYS = ("output_dir", "dataset_dir", "graphs_path", "tasks_dir", "images_dir")


def load_config(config_path):
    """Load a YAML config and turn every known path key into an absolute path."""
    with open(config_path, encoding="utf-8") as file:
        config = yaml.safe_load(file)

    for section in (config, config.get("data", {})):
        for key in PATH_KEYS:
            if key in section:
                section[key] = PROJECT_ROOT / section[key]

    config["config_path"] = Path(config_path).resolve()
    return config

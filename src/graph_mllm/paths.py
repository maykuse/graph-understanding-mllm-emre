"""Project folders and environment setup, shared by every pipeline step.

Every other module imports its paths from here, so no script hard-codes
a folder and the project works no matter where it is cloned.
"""

import os
import shutil
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CONFIG_DIR = PROJECT_ROOT / "configs"   # one YAML file per experiment
DATA_DIR = PROJECT_ROOT / "data"        # generated graphs, images, questions
RESULTS_DIR = PROJECT_ROOT / "results"  # model responses, evaluations, tables

# Default Windows install locations of the Graphviz program.
GRAPHVIZ_BIN_CANDIDATES = (
    Path("C:/Program Files/Graphviz/bin"),
    Path("C:/Program Files (x86)/Graphviz/bin"),
)


def load_environment():
    """Load API keys from the project's .env file into os.environ."""
    load_dotenv(PROJECT_ROOT / ".env")


def ensure_graphviz_on_path():
    """Make sure the Graphviz `dot` program can be found.

    The Python `graphviz` package only writes the graph description; the
    actual drawing is done by the `dot` executable. Windows installers often
    don't add it to PATH, so we add the default install folder ourselves.
    """
    if shutil.which("dot"):
        return

    for folder in GRAPHVIZ_BIN_CANDIDATES:
        if (folder / "dot.exe").exists():
            os.environ["PATH"] = f"{folder}{os.pathsep}{os.environ.get('PATH', '')}"
            return

    raise RuntimeError(
        "Graphviz `dot` not found. Install it from https://graphviz.org/download/ "
        "and tick 'Add Graphviz to the system PATH'."
    )

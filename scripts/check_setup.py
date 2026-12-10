"""Check that the environment is ready: libraries, Graphviz and API keys.

Run it once after setting up the project (in PyCharm: right-click > Run).
It draws one tiny test graph to data/setup_check.png.
"""

import importlib
import os

from graph_mllm.paths import DATA_DIR, ensure_graphviz_on_path, load_environment

REQUIRED_LIBRARIES = [
    "networkx", "graphviz", "PIL", "numpy", "pandas",
    "scipy", "matplotlib", "openai", "dotenv", "yaml", "tqdm",
]
API_KEYS = ["MORPHEUS_API_KEY", "MORPHEUS_BASE_URL"]


def check_libraries():
    for name in REQUIRED_LIBRARIES:
        module = importlib.import_module(name)
        print(f"  ok  {name} {getattr(module, '__version__', '')}")


def check_graphviz():
    import graphviz

    ensure_graphviz_on_path()
    graph = graphviz.Digraph()
    graph.edge("A", "B")
    graph.edge("B", "C")

    DATA_DIR.mkdir(exist_ok=True)
    output = graph.render(DATA_DIR / "setup_check", format="png", cleanup=True)
    print(f"  ok  Graphviz {'.'.join(map(str, graphviz.version()))}, test image: {output}")


def check_api_keys():
    load_environment()

    for key in API_KEYS:
        status = "ok " if os.getenv(key) else "MISSING"
        print(f"  {status} {key}")


if __name__ == "__main__":
    print("Libraries:")
    check_libraries()
    print("Graphviz:")
    check_graphviz()
    print("API keys (.env):")
    check_api_keys()

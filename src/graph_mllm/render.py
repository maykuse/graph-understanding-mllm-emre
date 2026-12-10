"""Draw a saved graph record as a PNG with Graphviz.

The drawing is fully described by:
- the layout engine (neato, fdp, sfdp, ...), which places the nodes,
  or fixed node positions computed beforehand (see layout.py),
- a style: Graphviz attributes for the whole graph, nodes and edges, plus
  whether edge labels are shown.

With fixed positions, Graphviz only draws (`neato -n2`): nodes stay exactly
where they are, so two images that differ only in label text have the same
geometry. Graphviz is deterministic: same input, same image.
"""

import graphviz
from PIL import Image

from graph_mllm.paths import ensure_graphviz_on_path


def render_graph(record, layout, style, image_path, positions=None):
    """Render one graph record; returns the image (width, height) in pixels.

    positions: optional {node: (x, y)} in points. If given, the layout engine
    is skipped and the nodes are drawn at exactly these positions.
    """
    ensure_graphviz_on_path()
    graph_class = graphviz.Digraph if record["direction"] == "directed" else graphviz.Graph
    dot = graph_class(
        engine="neato" if positions else layout,
        format="png",
        graph_attr=style.get("graph", {}),
        node_attr=style.get("node", {}),
        edge_attr=style.get("edge", {}),
    )

    # Add nodes in their saved order so the drawing doesn't depend on edge order.
    for node in record["nodes"]:
        pin = {"pos": "{},{}!".format(*positions[node])} if positions else {}
        # node_labels_visible: False draws empty ellipses (label study, no node names).
        text = {} if style.get("node_labels_visible", True) else {"label": ""}
        dot.node(node, **pin, **text)
    for source, target, label in record["edges"]:
        dot.edge(source, target, label=label if style.get("edge_labels", True) else None)

    image_path.parent.mkdir(parents=True, exist_ok=True)
    # neato_no_op=2 is `neato -n2`: use the given positions, only route and draw.
    dot.render(outfile=image_path, cleanup=True, neato_no_op=2 if positions else None)

    with Image.open(image_path) as image:
        return image.size

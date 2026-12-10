"""Example-image figures (Chapters 1-4), prompt figures (Section 5.7) and the summary table.

Usage:
    python scripts/make_extra_figures.py

Uses the style of make_thesis_figures.py and writes PDF + PNG to results/figures/.
The example images are real images of the generated datasets (data/generated/*/images),
so the datasets must be drawn first.
    fig_intro               Figure 1.1  the same graph in two layouts, two different answers
    fig_example_tasks       Figure 3.1  one Default graph with the five tasks and their answers
    fig_graph_families      Figure 4.2  one graph per graph type (Readable)
    fig_layouts             Figure 4.3  the same graph drawn with fdp, neato and sfdp
    fig_readability_AB      Section 4.5 the same graph under Default and Readable
    fig_edge_labels_BCFG    Appendix    the same graph under the four edge-label settings
    fig_star_conditions     Figure 4.6  the same directed star under Readable, Hub-Last, Isolated
    fig_arrowsize_closeup   Section 4.5 close-up of normal and double-size arrowheads
    fig_prompt_boxes        Section 5.7 the three listing prompts, key parts highlighted
    fig_prompts_full        Section 5.7 plain question vs. prompt per graph type (full sample)
    fig_prompts_by_edges    Figure 5.7  plain question vs. prompts across edge-count intervals
It also writes table_5_14_revised.csv (summary table: reference accuracy and change).
"""

import json
import textwrap

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch
from PIL import Image, ImageChops

import make_thesis_figures as base                      # style (rcParams), palette, helpers
from make_thesis_figures import (BLUE, ORANGE, MUTED, TEXT, TEXT2, WIDTH,
                                 FAMILY_NAMES, bars, load, percent_axis, save)
from graph_mllm.paths import PROJECT_ROOT

DATA = PROJECT_ROOT / "data" / "generated"
RESULTS = PROJECT_ROOT / "results"
GREEN, RED = "#1a7f37", "#c62828"                        # tick / cross marks only
BINS = [-1, 10, 15, 20, 30, 1000]                        # the thesis' edge-count intervals
BIN_LABELS = ["0–10", "11–15", "16–20", "21–30", ">30"]


# ---------------------------------------------------------------------------
# Image helpers
# ---------------------------------------------------------------------------
def image_table():
    """image_id -> image_path for every generated dataset used here."""
    paths = {}
    for folder in ["readability", "label_full_fgh", "label_full", "label_full_i"]:
        frame = pd.read_csv(DATA / folder / "images.csv")
        paths.update(dict(zip(frame.image_id, frame.image_path)))
    return paths


PATHS = image_table()


def picture(image_id, max_px=1400):
    """The rendered PNG, cropped to the drawing and scaled down for the panel."""
    image = Image.open(PROJECT_ROOT / PATHS[image_id]).convert("RGB")
    background = Image.new("RGB", image.size, (255, 255, 255))
    box = ImageChops.difference(image, background).getbbox()
    if box:
        pad = 20
        box = (max(box[0] - pad, 0), max(box[1] - pad, 0),
               min(box[2] + pad, image.width), min(box[3] + pad, image.height))
        image = image.crop(box)
    image.thumbnail((max_px, max_px), Image.LANCZOS)
    return image


def show(ax, image_id, title=None, subtitle=None):
    ax.imshow(picture(image_id))
    ax.set_axis_off()
    if title:
        ax.set_title(title, loc="center", fontsize=9, pad=4)
    if subtitle:
        ax.text(0.5, -0.04, subtitle, transform=ax.transAxes, ha="center", va="top",
                fontsize=7.5, color=TEXT2)


def panel_row(items, name, img_h, ncol=None, title_h=0.24, sub_h=0.0, gap=0.12, margin=0.04):
    """items: (image_id, title, subtitle). Each panel gets the same box; the image is centred
    in it and the title / subtitle sit at fixed heights, so they line up across panels."""
    ncol = ncol or len(items)
    nrow = int(np.ceil(len(items) / ncol))
    row_h = title_h + img_h + sub_h
    height = nrow * row_h + (nrow - 1) * gap
    fig = plt.figure(figsize=(WIDTH, height))
    col_w = WIDTH / ncol
    for k, (image_id, title, subtitle) in enumerate(items):
        r, c = divmod(k, ncol)
        in_row = min(ncol, len(items) - r * ncol)        # a shorter last row is centred
        shift = (ncol - in_row) * col_w / 2
        top = height - r * (row_h + gap)
        y_img = top - title_h - img_h
        ax = fig.add_axes([(shift + c * col_w + margin) / WIDTH, y_img / height,
                           (col_w - 2 * margin) / WIDTH, img_h / height])
        ax.imshow(picture(image_id, max_px=2000))
        ax.set_axis_off()
        centre = (shift + (c + 0.5) * col_w) / WIDTH
        if title:
            fig.text(centre, (top - 0.03) / height, title, ha="center", va="top",
                     fontsize=8.5, fontweight="bold", color=TEXT)
        if subtitle:
            fig.text(centre, (y_img - 0.03) / height, subtitle, ha="center", va="top",
                     fontsize=7.5, color=TEXT2)
    save(fig, name)


# ---------------------------------------------------------------------------
# Chapters 1-4: example images
# ---------------------------------------------------------------------------
def fig_example_tasks():
    image_id = "A_er_directed_0124_fdp"
    with open(DATA / "readability/tasks.jsonl", encoding="utf-8") as file:
        tasks = [json.loads(line) for line in file if f'"{image_id}"' in line]
    order = ["NNu", "EN", "DC", "DQ", "NQ"]
    names = {"NNu": "Node number (NNu)", "EN": "Edge number (EN)", "DC": "Directedness (DC)",
             "DQ": "Degree (DQ)", "NQ": "Neighbors (NQ)"}
    tasks = sorted(tasks, key=lambda t: order.index(t["task_short"]))

    fig = plt.figure(figsize=(WIDTH, 2.7))
    ax_img = fig.add_axes([0.0, 0.02, 0.36, 0.96])
    show(ax_img, image_id)
    ax = fig.add_axes([0.39, 0.0, 0.59, 1.0])
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    top, step = 0.90, 0.168
    ax.text(0.0, 0.985, "Task", fontsize=8.5, fontweight="bold", va="top")
    ax.text(0.29, 0.985, "Question", fontsize=8.5, fontweight="bold", va="top")
    ax.text(0.84, 0.985, "Answer", fontsize=8.5, fontweight="bold", va="top")
    ax.plot([0, 1], [0.925, 0.925], color="#999999", linewidth=0.7)
    for k, task in enumerate(tasks):
        y = top - k * step
        question = task["question"].split("\n")[0]
        ax.text(0.0, y - 0.02, names[task["task_short"]], fontsize=8, va="top", color=TEXT2)
        ax.text(0.29, y - 0.02, "\n".join(textwrap.wrap(question, 33)), fontsize=8, va="top")
        ax.text(0.84, y - 0.02, task["expected"], fontsize=8, va="top", fontweight="bold")
        if k < len(tasks) - 1:
            ax.plot([0, 1], [y - step + 0.01] * 2, color="#e0e0e0", linewidth=0.6)
    save(fig, "fig_example_tasks")


def fig_graph_families():
    graphs = [("ba_undirected_0047", "BA"), ("sbm_undirected_0000", "SBM"),
              ("sfn_undirected_0014", "SFN"), ("er_undirected_0008", "ER"),
              ("star_undirected_0000", "Star")]
    items = [(f"B_{g}_sfdp", name, None) for g, name in graphs]
    panel_row(items, "fig_graph_families", img_h=2.05, ncol=3, gap=0.12, margin=0.03)


def fig_layouts():
    g = "er_undirected_0059"
    items = [(f"B_{g}_{layout}", layout, None) for layout in ["fdp", "neato", "sfdp"]]
    panel_row(items, "fig_layouts", img_h=1.95)


def fig_readability_AB():
    g = "sbm_undirected_0084"
    items = [(f"A_{g}_neato", "Default", None),
             (f"B_{g}_neato", "Readable", None)]
    panel_row(items, "fig_readability_AB", img_h=2.7)


def fig_edge_labels_BCFG():
    g = "er_directed_0034"
    items = [(f"B_{g}_sfdp", "Readable: random labels R1–R10", None),
             (f"C_{g}_sfdp", "No-Edge-Labels: no edge labels", None),
             (f"F_{g}_sfdp", "Same-Edge-Label: “R” on every edge", None),
             (f"G_{g}_sfdp", "Numbered-Edges: edges numbered 1…m", None)]
    panel_row(items, "fig_edge_labels_BCFG", img_h=2.05, ncol=2)


def fig_star_conditions():
    """B / O / I on one small directed star, all panels at the same scale
    (the extra node in I would otherwise shrink that drawing)."""
    g = "star_directed_0010"          # 8 nodes, arrows both to and from the hub
    items = [(f"B_{g}_sfdp", "Readable (hub E1)"),
             (f"O_{g}_sfdp", "Hub-Last (hub renamed E8)"),
             (f"I_{g}_sfdp", "Isolated (node E9 added)")]
    images = [picture(i, max_px=10000) for i, _ in items]
    ncol, title_h, gap, margin = 2, 0.28, 0.12, 0.05
    col_w = WIDTH / ncol
    # one scale for all panels: the largest that lets every drawing fit its column
    scale = min((col_w - 2 * margin) / im.width for im in images)
    row_h = [max(im.height for im in images[r * ncol:(r + 1) * ncol]) * scale
             for r in range(2)]
    height = 2 * title_h + sum(row_h) + gap
    fig = plt.figure(figsize=(WIDTH, height))
    for k, ((_, title), im) in enumerate(zip(items, images)):
        r, c = divmod(k, ncol)
        in_row = min(ncol, len(items) - r * ncol)
        shift = (ncol - in_row) * col_w / 2               # centre the single panel
        top = height - r * (title_h + row_h[0] + gap)
        w, h = im.width * scale, im.height * scale
        x = shift + c * col_w + (col_w - w) / 2
        y = top - title_h - (row_h[r] + h) / 2
        ax = fig.add_axes([x / WIDTH, y / height, w / WIDTH, h / height])
        ax.imshow(im)
        ax.set_axis_off()
        fig.text((shift + (c + 0.5) * col_w) / WIDTH, (top - 0.03) / height, title,
                 ha="center", va="top", fontsize=9, fontweight="bold", color=TEXT)
    save(fig, "fig_star_conditions")


# ---------------------------------------------------------------------------
# Section 5.7: prompts on the full sample
# ---------------------------------------------------------------------------
PROMPTS = [("readability/C", "followup/fu18_full_numbered_pass", "Numbered single pass",
            "Plain question (No-Edge-Labels)", "Numbered single pass", ORANGE),
           ("readability/B", "followup/fu19_full_label_list", "Label-anchored list",
            "Plain question (Readable)", "Label-anchored list", BLUE)]


def fig_prompts_full():
    families = ["ba", "sbm", "er", "sfn", "star"]
    groups = [FAMILY_NAMES[f] for f in families] + ["Directed", "Undirected", "All"]
    x = np.arange(len(groups)).astype(float)
    x[5:] += 0.4                                     # gap before the direction groups
    x[7:] += 0.4                                     # and before "All"

    def accuracy(frame):
        acc = frame.groupby("family").correct.mean().reindex(families) * 100
        by_dir = frame.groupby("direction").correct.mean() * 100
        return list(acc.values) + [by_dir["directed"], by_dir["undirected"], frame.correct.mean() * 100]

    fig, axes = plt.subplots(2, 1, figsize=(WIDTH, 4.6), sharex=True)
    for ax, (plain, prompt, title, plain_name, prompt_name, color) in zip(axes, PROMPTS):
        w = 0.38
        for offset, folder, c, name in [(-w / 2, plain, MUTED, plain_name),
                                        (w / 2, prompt, color, prompt_name)]:
            values = accuracy(load(folder))
            bars(ax, x + offset, values, w, c, name)
            for xi, v in zip(x + offset, values):
                ax.annotate(f"{v:.0f}", (xi, v), xytext=(0, 2), textcoords="offset points",
                            ha="center", va="bottom", fontsize=6.8, color=TEXT2)
        ax.set_title(title)
        percent_axis(ax)
        ax.set_ylim(0, 105)
        ax.set_ylabel("Edge-count accuracy")
        ax.legend(ncol=2, loc="upper right", bbox_to_anchor=(1.0, 1.16), handlelength=1.0)
    axes[1].set_xticks(x, groups)
    fig.tight_layout(h_pad=1.5)
    save(fig, "fig_prompts_full")


def fig_prompts_by_edges():
    runs = [("readability/B", "Plain question (Readable)", BLUE, "--"),
            ("followup/fu19_full_label_list", "Label-anchored list (Readable)", BLUE, "-"),
            ("readability/C", "Plain question (No-Edge-Labels)", ORANGE, "--"),
            ("followup/fu18_full_numbered_pass", "Numbered single pass (No-Edge-Labels)", ORANGE, "-")]
    fig, ax = plt.subplots(figsize=(WIDTH, 3.0))
    x = np.arange(len(BIN_LABELS))
    n = None
    for folder, label, color, style in runs:
        d = load(folder)
        groups = d.groupby(pd.cut(d.num_edges, BINS, labels=BIN_LABELS), observed=False)
        acc = groups.correct.mean() * 100
        n = groups.size()
        ax.plot(x, acc.values, style, color=color, linewidth=2, marker="o", markersize=5,
                markeredgecolor="white", markeredgewidth=1, label=label)
    ax.set_xticks(x, [f"{l}\n{c:,} images" for l, c in zip(BIN_LABELS, n)])
    percent_axis(ax)
    ax.set_ylim(0, 105)
    ax.grid(axis="x", visible=False)
    ax.set_xlabel("Number of edges in the graph")
    ax.set_ylabel("Edge-count accuracy")
    ax.legend(ncol=2, loc="lower left", bbox_to_anchor=(0, 1.0), handlelength=3.2,
              columnspacing=1.6)
    save(fig, "fig_prompts_by_edges")


# ---------------------------------------------------------------------------
# Table 5.14 (revised): reference accuracy and change in percentage points
# ---------------------------------------------------------------------------
def acc(frame):
    return 100 * frame.correct.mean()


def table_5_14():
    b, c = load("readability/B"), load("readability/C")
    stars = lambda f: f[(f.family == "star") & (f.direction == "directed")]
    directed = lambda f: f[f.direction == "directed"]
    off = base.official()
    off_en = off[off.task_short == "EN"]
    n_run = load("followup/fu26_full_big_arrows")
    fu21 = load("followup/fu21_full_edge_label_text")
    plain300, num300, lab300 = (load(f"followup/{f}") for f in
                                ["fu13_official_plain", "fu14_official_numbered_pass",
                                 "fu15_official_label_list"])
    rows = [
        ("VGCure benchmark (official images)", None, None, None, None, None),
        ("All graph types, our model", f"{len(off_en):,}", "Qwen2-VL in VGCure", 16.38, acc(off_en), None),
        ("Synthetic types, numbered single pass", f"{len(num300)}", "Plain question", acc(plain300), acc(num300), None),
        ("Synthetic types, label-anchored list", f"{len(lab300)}", "Plain question", acc(plain300), acc(lab300), None),
        ("Generated dataset: drawing conditions", None, None, None, None, None),
        ("Default", "4,020", "VGCure synthetic types", 50.6, acc(load("readability/A")), None),
        ("Readable", "4,020", "Default", acc(load("readability/A")), acc(b), None),
        ("No-Edge-Labels", "4,020", "Readable", acc(b), acc(c), None),
        ("Same-Edge-Label", "4,020", "Readable", acc(b), acc(fu21[fu21.condition == "F"]), None),
        ("Numbered-Edges", "4,020", "Readable", acc(b), acc(fu21[fu21.condition == "G"]), None),
        ("Generated dataset: directed graphs", None, None, None, None, None),
        ("No-Arrows", "2,010", "Readable, directed", acc(directed(b)), acc(load("followup/fu17_full_no_arrowheads")), None),
        ("Big-Arrows", f"{len(n_run):,}", "Readable, directed", acc(directed(b)), acc(n_run), None),
        ("Generated dataset: directed stars", None, None, None, None, None),
        ("Hub-Last", "402", "Readable", acc(stars(b)), acc(stars(load("followup/fu16_full_hub_last"))), None),
        ("Isolated", "402", "Readable", acc(stars(b)), acc(stars(load("followup/fu25_full_isolated_node"))), None),
        ("Edge-list prompt (Readable)", "402", "Readable", acc(stars(b)), acc(stars(load("followup/fu23_edge_list_directed_B_stars"))), None),
        ("Topology prompt (Readable)", "402", "Readable", acc(stars(b)), acc(stars(load("followup/fu24_topology_prompt_stars"))), None),
        ("Generated dataset: prompts on all graphs", None, None, None, None, None),
        ("Numbered single pass (No-Edge-Labels)", "4,020", "Plain question (No-Edge-Labels)", acc(c), acc(load("followup/fu18_full_numbered_pass")), None),
        ("Label-anchored list (Readable)", "4,020", "Plain question (Readable)", acc(b), acc(load("followup/fu19_full_label_list")), None),
    ]
    table = pd.DataFrame(rows, columns=["setting", "images", "reference", "reference_acc", "accuracy", "change_pp"])
    table["change_pp"] = table.accuracy - table.reference_acc
    for col in ["reference_acc", "accuracy", "change_pp"]:
        table[col] = table[col].astype(float).round(1)
    base.OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(base.OUT / "table_5_14_revised.csv", index=False)
    print(table.to_string())


def fig_intro():
    """Introduction: the same graph, the same question, two layouts, two answers.
    Real condition-A images and real model answers (sfn_undirected_0109, 9 edges)."""
    g = "sfn_undirected_0109"
    panels = [  # layout, model answer, correct?
        ("fdp", "10", False),
        ("neato", "9", True),
    ]
    images = [picture(f"A_{g}_{layout}", max_px=10000) for layout, _, _ in panels]

    q_h, head_h, img_h, ans_h, mid_w = 0.50, 0.30, 3.05, 0.55, 0.62
    col_w = (WIDTH - mid_w) / 2
    height = q_h + head_h + img_h + ans_h
    fig = plt.figure(figsize=(WIDTH, height))
    to_fig = lambda x, y: (x / WIDTH, y / height)                      # inches -> figure

    def box(x, y, w, h, face, edge, lw=0.8, r=0.06):
        fig.patches.append(FancyBboxPatch(to_fig(x, y), w / WIDTH, h / height,
                                          boxstyle=f"round,pad=0,rounding_size={r / height}",
                                          transform=fig.transFigure, fc=face, ec=edge, lw=lw))

    # Question shared by both panels
    box(0.0, height - q_h + 0.08, WIDTH, q_h - 0.14, "#f3f6fb", "#c9d6ea")
    fig.text(*to_fig(0.15, height - q_h / 2 + 0.01), "Question", ha="left", va="center",
             fontsize=9, fontweight="bold", color=BLUE)
    fig.text(*to_fig(0.95, height - q_h / 2 + 0.01), "How many edges are there in this graph?",
             ha="left", va="center", fontsize=10.5, color=TEXT)
    fig.text(*to_fig(WIDTH - 0.15, height - q_h / 2 + 0.01), "Correct answer: 9", ha="right",
             va="center", fontsize=9, color=TEXT2)

    for k, ((layout, answer, ok), im) in enumerate(zip(panels, images)):
        x0 = k * (col_w + mid_w)
        top = height - q_h
        # panel frame and layout name
        box(x0, ans_h - 0.02, col_w, head_h + img_h + 0.02, "none", MUTED, lw=0.7)
        fig.text(*to_fig(x0 + col_w / 2, top - head_h / 2), f"Layout: {layout}", ha="center",
                 va="center", fontsize=9.5, fontweight="bold", color=TEXT)
        # image, scaled to the panel height
        h = img_h - 0.12
        w = min(col_w - 0.2, h * im.width / im.height)
        h = w * im.height / im.width
        ix, iy = x0 + (col_w - w) / 2, ans_h + (img_h - h) / 2
        ax = fig.add_axes([*to_fig(ix, iy), w / WIDTH, h / height])
        ax.imshow(im)
        ax.set_axis_off()
        if not ok:  # mark where edge E3-E4 runs along node E1
            ax.add_patch(plt.Circle((1048, 945), 150, fill=False, ec=RED, lw=1.4, ls=(0, (3, 2))))
            ax.annotate("edge E3–E4 runs\nthrough node E1", xy=(900, 1040),
                        xytext=(40, 1720), fontsize=7.5, color=RED, ha="left", va="center",
                        arrowprops=dict(arrowstyle="-|>", color=RED, lw=0.9,
                                        connectionstyle="arc3,rad=-0.25"))
        # model answer
        color = GREEN if ok else RED
        box(x0 + 0.35, 0.06, col_w - 0.7, ans_h - 0.16, "white", color, lw=1.2)
        fig.text(*to_fig(x0 + col_w / 2 - 0.12, 0.06 + (ans_h - 0.16) / 2),
                 f"Model answer:  {answer}", ha="center", va="center", fontsize=10.5,
                 fontweight="bold", color=TEXT)
        fig.text(*to_fig(x0 + col_w - 0.55, 0.06 + (ans_h - 0.16) / 2),
                 "✓" if ok else "✗", ha="center", va="center", fontsize=15,
                 fontweight="bold", color=color, fontfamily="DejaVu Sans")

    # arrow between the panels
    mid = col_w + mid_w / 2
    y = ans_h + img_h / 2
    fig.patches.append(plt.matplotlib.patches.FancyArrowPatch(
        to_fig(col_w + 0.1, y), to_fig(col_w + mid_w - 0.1, y), transform=fig.transFigure,
        arrowstyle="-|>", mutation_scale=14, lw=1.4, color=TEXT2))
    fig.text(*to_fig(mid, y + 0.42), "same\ngraph,\nnew\nlayout", ha="center", va="center",
             fontsize=7.5, color=TEXT2, linespacing=1.15)
    save(fig, "fig_intro")


# ---------------------------------------------------------------------------
# Prompt comparison (three boxes, key parts highlighted)
# ---------------------------------------------------------------------------
PROMPT_BOXES = [
    ("(a) Edge list",
     '[[List every edge]] in this graph, one per line, in the form (node, node) [...]. '
     'For an arrow, write (start node, end node). After the list, write '
     '[[the number of edges in your list]] [...] "Answer: <number>".'),
    ("(b) Numbered single pass",
     '[[Go through the drawing once, edge by edge]], and write each line or arrow exactly '
     'once. [[Do not go node by node.]] Write each edge as a [[numbered line]] in the form '
     '"k. (node, node)" [...]. [[Do not recheck or recount.]] Then write '
     '[[the number of your last line]] [...] "Answer: <number>".'),
    ("(c) Label-anchored list",
     '[[Every edge]] in this graph [[carries exactly one edge label]] [...]. '
     '[[Find every edge label]] in the image, and for each one write the edge it sits on '
     'as a [[numbered line]] in the form "k. label: (node, node)" [...]. Then write '
     '[[the number of your last line]] [...] "Answer: <number>".'),
]
HIGHLIGHT = "#cfe3f7"


def _wrap_marked(text, width):
    """Greedy word wrap of text with [[...]] highlights; returns [(line, flags)]."""
    chars, flags, on, i = [], [], False, 0
    while i < len(text):
        if text.startswith("[[", i):
            on, i = True, i + 2
        elif text.startswith("]]", i):
            on, i = False, i + 2
        else:
            chars.append(text[i]); flags.append(on); i += 1
    words, cur = [], []                     # words as lists of (char, flag), split at spaces
    for c, f in zip(chars, flags):
        if c == " ":
            words.append(cur); cur = []
        else:
            cur.append((c, f))
    words.append(cur)
    lines, line = [], []
    for w in words:
        extra = len(w) + (1 if line else 0)
        if line and len(line) + extra > width:
            lines.append(line); line = []
        if line:                            # space is highlighted only inside a highlight
            prev, nxt = line[-1][1], w[0][1] if w else False
            line.append((" ", prev and nxt))
        line.extend(w)
    lines.append(line)
    return [("".join(c for c, _ in l), [f for _, f in l]) for l in lines]


def fig_prompt_boxes():
    font, mono_ratio = 7.4, 0.602           # DejaVu Sans Mono advance = 0.602 em
    cw, lh, pad = font * mono_ratio, font * 1.42, 6.0
    n, gap = len(PROMPT_BOXES), 0.10
    box_w = (WIDTH - gap * (n - 1)) / n
    chars = int((box_w * 72 - 2 * pad) // cw)
    wrapped = [_wrap_marked("... " + body + " ...", chars) for _, body in PROMPT_BOXES]
    rows = max(len(w) for w in wrapped)
    title_h = 0.24
    box_h = (rows * lh + 2 * pad) / 72
    fig = plt.figure(figsize=(WIDTH, box_h + title_h + 0.02))
    H = box_h + title_h + 0.02
    for k, ((title, _), lines) in enumerate(zip(PROMPT_BOXES, wrapped)):
        x0 = k * (box_w + gap)
        ax = fig.add_axes([x0 / WIDTH, 0.01 / H, box_w / WIDTH, box_h / H])
        ax.set_xlim(0, box_w * 72); ax.set_ylim(0, box_h * 72); ax.axis("off")
        ax.add_patch(plt.Rectangle((0.5, 0.5), box_w * 72 - 1, box_h * 72 - 1,
                                   fc="#fafafa", ec=TEXT2, lw=0.8))
        fig.text((x0 + 0.02) / WIDTH, (box_h + 0.07) / H, title, ha="left", va="bottom",
                 fontsize=8.5, fontweight="bold", color=TEXT)
        top = box_h * 72 - pad
        for r, (line, flags) in enumerate(lines):
            y = top - (r + 1) * lh
            c = 0
            while c < len(flags):          # one rectangle per highlighted run
                if flags[c]:
                    e = c
                    while e < len(flags) and flags[e]:
                        e += 1
                    ax.add_patch(plt.Rectangle((pad + c * cw, y - font * 0.28), (e - c) * cw,
                                               font * 1.22, fc=HIGHLIGHT, ec="none", lw=0))
                    c = e
                else:
                    c += 1
            ax.text(pad, y, line, fontsize=font, fontfamily="DejaVu Sans Mono",
                    color=TEXT, ha="left", va="baseline")
    save(fig, "fig_prompt_boxes")


def fig_arrowsize_closeup():
    """Close-up of the same hub in Readable and Big-Arrows (arrowheads at double size)."""
    g = "star_directed_0010_sfdp"
    files = [("Readable (default arrowheads)", DATA / "readability/images/B/star_directed" / f"B_{g}.png"),
             ("Big-Arrows (arrowheads at double size)", DATA / "label_n_full/images/N/star_directed" / f"N_{g}.png")]
    box = (820, 760, 1540, 1290)                       # same region around the hub E1 in both
    crops = [Image.open(path).convert("RGB").crop(box) for _, path in files]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, WIDTH / 2 * box_ratio(box) + 0.35))
    for ax, (title, _), im in zip(axes, files, crops):
        ax.imshow(im)
        ax.set_title(title, fontsize=9, pad=5)
        ax.set_xticks([]); ax.set_yticks([])
        for side in ax.spines.values():
            side.set_visible(True); side.set_edgecolor(MUTED); side.set_linewidth(0.8)
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.01, top=0.9, wspace=0.05)
    save(fig, "fig_arrowsize_closeup")


def box_ratio(box):
    return (box[3] - box[1]) / (box[2] - box[0])


if __name__ == "__main__":
    fig_intro()
    fig_example_tasks()
    fig_graph_families()
    fig_layouts()
    fig_readability_AB()
    fig_edge_labels_BCFG()
    fig_star_conditions()
    fig_arrowsize_closeup()
    fig_prompt_boxes()
    fig_prompts_full()
    fig_prompts_by_edges()
    table_5_14()

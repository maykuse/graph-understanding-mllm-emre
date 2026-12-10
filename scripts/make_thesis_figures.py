"""Result figures of Chapter 5, drawn from the scored result files.

Usage:
    python scripts/make_thesis_figures.py

Writes PDF (for LaTeX) and PNG (for previews) to results/figures/:
    fig_en_avg_edge_count          Figure 5.1  EN accuracy per VGCure graph type vs. average edges
    fig_layout_consistency         Section 5.3 how many of the three layouts of a graph are correct
    fig_layout_consistency_family  Section 5.3 the same, per graph type
    fig_layout_by_condition        Figure 5.3  EN per layout under the five drawing conditions
    fig_arrowheads                 Section 5.4 directed graphs with and without arrowheads
    fig_star_answers               Figure 5.5  answers for directed stars (correct / n / other)
Also defines the shared style (palette, fonts) and helpers used by the other figure scripts.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from graph_mllm.paths import PROJECT_ROOT

RESULTS = PROJECT_ROOT / "results"
OUT = RESULTS / "figures"

# ---------------------------------------------------------------------------
# Style: one palette and one set of rules for every figure
# ---------------------------------------------------------------------------
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"      # categorical slots 1-3
MUTED = "#b8b8b8"          # baseline bars
TEXT, TEXT2, GRID = "#191919", "#333333", "#e6e6e6"
LAYOUT_COLORS = {"fdp": ORANGE, "neato": AQUA, "sfdp": BLUE}

FAMILY_NAMES = {"ba": "BA", "er": "ER", "sbm": "SBM", "sfn": "SFN", "star": "Star",
                "dblp": "DBLP", "dbpedia": "DBpedia", "openflights": "OpenFlights",
                "pubchemqc": "PubChemQC", "social_network": "Social"}
SYNTHETIC = ["ba", "sbm", "er", "sfn", "star"]      # sorted by mean edges, high to low
# Descriptive condition names used in the thesis (letters are only internal folder names).
NAMES = {"A": "Default", "B": "Readable", "C": "No-Edge-Labels", "D": "Letters",
         "E": "Letters-No-Edge-Labels", "F": "Same-Edge-Label", "G": "Numbered-Edges",
         "M": "No-Arrows", "N": "Big-Arrows", "O": "Hub-Last", "I": "Isolated"}
WIDTH = 6.3                                          # LaTeX text width in inches

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9,
    "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.5,
    "text.color": TEXT, "axes.labelcolor": TEXT2,
    "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.edgecolor": "#555555", "axes.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7,
    "axes.axisbelow": True, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "xtick.major.size": 0, "ytick.major.size": 0,
    "legend.frameon": False, "figure.dpi": 150, "savefig.dpi": 300,
    "pdf.fonttype": 42,
})


def load(folder, task="EN"):
    """Scored responses of one run, restricted to one task."""
    frame = pd.read_csv(RESULTS / folder / "scored_responses.csv")
    return frame[frame.task_short == task].copy()


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("wrote", OUT / f"{name}.pdf")


def percent_axis(ax, axis="y"):
    lim = (ax.set_ylim if axis == "y" else ax.set_xlim)
    ticks = (ax.set_yticks if axis == "y" else ax.set_xticks)
    lim(0, 100)
    ticks(range(0, 101, 20))
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(lambda v, _: f"{v:.0f}%")
    ax.grid(axis="x" if axis == "y" else "y", visible=False)


def bars(ax, x, values, width, color, label=None):
    """Bars with a thin white gap between neighbours."""
    return ax.bar(x, values, width, color=color, label=label, edgecolor="white", linewidth=0.8)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def official():
    frame = pd.read_csv(RESULTS / "vgcure_qwen38_full/scored_responses.csv")
    frame = frame[frame.format == "qa"].copy()
    frame["family"] = frame.structure
    return frame


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def fig_en_avg_edge_count():
    """Figure 5.1: EN accuracy of every VGCure graph type against its average number of edges.
    Redrawn in the style of the other figures (the thesis version was drawn by hand)."""
    en = official().query("task_short == 'EN'").assign(e=lambda d: pd.to_numeric(d.expected))
    per_type = en.groupby("family").agg(accuracy=("correct", "mean"), edges=("e", "mean"))
    fig, ax = plt.subplots(figsize=(WIDTH, 3.2))
    for family, row in per_type.iterrows():
        color = BLUE if family in SYNTHETIC else ORANGE
        ax.scatter(row.edges, 100 * row.accuracy, s=36, color=color, edgecolor="white", zorder=3)
        ax.annotate(FAMILY_NAMES[family], (row.edges, 100 * row.accuracy), xytext=(5, 3),
                    textcoords="offset points", fontsize=8, color=TEXT2, zorder=4)
    ax.scatter([], [], color=BLUE, label="Synthetic types")
    ax.scatter([], [], color=ORANGE, label="Real-world types")
    ax.set_xlabel("Average number of edges per graph")
    ax.set_ylabel("Edge-count accuracy (EN)")
    percent_axis(ax, axis="y")
    ax.grid(axis="x", visible=True)
    ax.legend(loc="upper right")
    save(fig, "fig_en_avg_edge_count")


def _consistency_base():
    frame = load("readability/A")
    k = frame.groupby("graph_id").correct.sum().rename("k")
    return frame.merge(k, left_on="graph_id", right_index=True), k


def fig_layout_consistency():
    """Default: in how many of its 3 layouts each graph is counted correctly. The mixed bars
    are split by layout: for 1 of 3, the layout that is correct; for 2 of 3, the one that is wrong."""
    frame, k = _consistency_base()
    total = len(k)
    counts = k.value_counts().reindex(range(4), fill_value=0)
    one = frame[(frame.k == 1) & frame.correct.astype(bool)].layout.value_counts()
    two = frame[(frame.k == 2) & ~frame.correct.astype(bool)].layout.value_counts()
    layouts = ["fdp", "neato", "sfdp"]

    fig, ax = plt.subplots(figsize=(WIDTH * 0.8, 3.4))
    w = 0.62
    for x in (0, 3):
        ax.bar(x, 100 * counts[x] / total, w, color=MUTED, edgecolor="white", zorder=2)
    for x, split in ((1, one), (2, two)):
        bottom = 0.0
        for layout in layouts:
            v = 100 * split.get(layout, 0) / total
            ax.bar(x, v, w, bottom=bottom, color=LAYOUT_COLORS[layout], edgecolor="white",
                   linewidth=1.2, zorder=2, label=layout if x == 1 else None)
            ax.text(x, bottom + v / 2, f"{layout}\n{split.get(layout, 0)}", ha="center",
                    va="center", fontsize=7.3, color="white", zorder=3, linespacing=1.05)
            bottom += v
    for x in range(4):
        h = 100 * counts[x] / total
        ax.annotate(f"{h:.1f}%", (x, h), xytext=(0, 4), textcoords="offset points",
                    ha="center", fontsize=8.5, color=TEXT)
        ax.annotate(f"{counts[x]} graphs", (x, h), xytext=(0, 15), textcoords="offset points",
                    ha="center", fontsize=7.5, color=TEXT2)
    ax.set_xticks(range(4), ["0 of 3", "1 of 3\nsplit by the\ncorrect layout",
                             "2 of 3\nsplit by the\nwrong layout", "3 of 3"])
    ax.set_xlabel("Layouts in which the edge count is correct")
    ax.set_xlim(-0.55, 3.55)
    ax.set_ylim(0, 35)
    ax.set_yticks(range(0, 36, 10))
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    ax.set_ylabel(f"Share of graphs (n = {total:,})")
    ax.grid(axis="x", visible=False)
    save(fig, "fig_layout_consistency")


def fig_layout_consistency_family():
    """Same bars as fig_layout_consistency, each split by graph type."""
    frame, k = _consistency_base()
    fam = frame.groupby("graph_id").family.first()
    table = pd.crosstab(k, fam).reindex(range(4), fill_value=0)
    order = ["ba", "sbm", "er", "sfn", "star"]
    colors = {"ba": "#1f5fa8", "sbm": "#6aa5e8", "er": "#b9d4f3", "sfn": "#f6b48f", "star": ORANGE}
    total = len(k)
    fig, ax = plt.subplots(figsize=(WIDTH * 0.8, 3.4))
    bottom = np.zeros(4)
    for f in order:
        v = 100 * table[f].values / total
        ax.bar(range(4), v, 0.62, bottom=bottom, color=colors[f], label=FAMILY_NAMES[f],
               edgecolor="white", linewidth=1.2, zorder=2)
        for x in range(4):
            if v[x] >= 2.0:
                ax.text(x, bottom[x] + v[x] / 2, f"{table.loc[x, f]}", ha="center", va="center",
                        fontsize=7.3, zorder=3, color="white" if f in ("ba", "star") else TEXT)
        bottom += v
    for x in range(4):
        ax.annotate(f"{bottom[x]:.1f}%", (x, bottom[x]), xytext=(0, 4), textcoords="offset points",
                    ha="center", fontsize=8.5, color=TEXT)
    ax.set_xticks(range(4), ["0 of 3", "1 of 3", "2 of 3", "3 of 3"])
    ax.set_xlabel("Layouts in which the edge count is correct")
    ax.set_ylim(0, 35)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    ax.set_ylabel(f"Share of graphs (n = {total:,})")
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=5, loc="lower left", bbox_to_anchor=(0, 1.0), handlelength=1.0)
    save(fig, "fig_layout_consistency_family")


def fig_layout_by_condition():
    """Grouped bars: EN accuracy per layout engine for conditions A-E (Table 5.6)."""
    conditions = list("ABCDE")
    layouts = ["fdp", "neato", "sfdp"]
    acc = pd.DataFrame({c: load(f"readability/{c}").groupby("layout").correct.mean() * 100
                        for c in conditions}).loc[layouts]

    fig, ax = plt.subplots(figsize=(WIDTH, 3.2))
    x = np.arange(len(conditions))
    w = 0.26
    for i, layout in enumerate(layouts):
        values = acc.loc[layout, conditions]
        bars(ax, x + (i - 1) * w, values, w, LAYOUT_COLORS[layout], label=layout)
        for xi, v in zip(x + (i - 1) * w, values):
            ax.annotate(f"{v:.1f}", (xi, v), xytext=(0, 2.5), textcoords="offset points",
                        ha="center", fontsize=6.8, color=TEXT2)
    ax.set_xticks(x, [NAMES[c] for c in conditions])
    ax.set_xlabel("Drawing condition")
    ax.set_ylabel("Edge-count accuracy (EN)")
    percent_axis(ax, axis="y")
    ax.set_ylim(0, 80)
    ax.set_yticks(range(0, 81, 20))
    ax.legend(ncol=3, loc="lower left", bbox_to_anchor=(0, 1.0), handlelength=1.0)
    save(fig, "fig_layout_by_condition")


def fig_arrowheads():
    """Directed graphs with (B) and without (M) arrowheads, and undirected graphs (B), per family."""
    b = load("readability/B")
    m = load("followup/fu17_full_no_arrowheads")
    order = ["ba", "er", "sbm", "sfn", "star"]

    def per_family(frame):
        acc = frame.groupby("family").correct.mean().reindex(order) * 100
        return pd.concat([acc, pd.Series({"all": frame.correct.mean() * 100})])

    with_arrows = per_family(b[b.direction == "directed"])
    without = per_family(m)
    undirected = per_family(b[b.direction == "undirected"])
    labels = [FAMILY_NAMES[f] for f in order] + ["All"]

    fig, ax = plt.subplots(figsize=(WIDTH, 3.2))
    x = np.arange(len(labels)).astype(float)
    x[-1] += 0.35                                     # small gap before "All"
    w = 0.27
    series = [(with_arrows, MUTED, TEXT, "Directed, Readable (with arrowheads)"),
              (without, BLUE, "white", "Directed, No-Arrows"),
              (undirected, AQUA, "white", "Undirected, Readable")]
    for i, (values, color, ink, name) in enumerate(series):
        xs = x + (i - 1) * w
        bars(ax, xs, values.values, w, color, label=name)
        for xi, v in zip(xs, values.values):   # values just above each bar
            ax.annotate(f"{v:.0f}", (xi, v), xytext=(0, 2), textcoords="offset points",
                        ha="center", va="bottom", fontsize=6.8, color=TEXT2)
    ax.set_xticks(x, labels)
    ax.set_ylabel("Edge-count accuracy (EN)")
    percent_axis(ax, axis="y")
    ax.legend(ncol=3, loc="lower left", bbox_to_anchor=(0, 1.0), handlelength=1.0,
              columnspacing=1.2)
    save(fig, "fig_arrowheads")


def fig_star_answers():
    """Directed stars: share of correct answers, answers = n and other answers (B, O, C)."""
    runs = [("B", "Readable\nhub E1, edge labels", "readability/B"),
            ("O", "Hub-Last\nhub En, edge labels", "followup/fu16_full_hub_last"),
            ("C", "No-Edge-Labels\nhub E1, no edge labels", "readability/C")]
    rows = []
    for _, label, folder in runs:
        frame = load(folder)
        frame = frame[(frame.family == "star") & (frame.direction == "directed")]
        err = pd.to_numeric(frame.parsed, errors="coerce") - frame.num_edges
        rows.append({"label": label, "correct": 100 * (err == 0).mean(),
                     "n": 100 * (err == 1).mean(), "other": 100 * (~err.isin([0, 1])).mean()})
    data = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(WIDTH * 0.75, 3.3))
    x = np.arange(len(data))
    w = 0.55
    bottom = np.zeros(len(data))
    for key, color, name, ink in [("correct", BLUE, "Correct (n − 1)", "white"),
                                  ("n", ORANGE, "Answer = n", "white"),
                                  ("other", MUTED, "Other answers", TEXT)]:
        values = data[key].values
        ax.bar(x, values, w, bottom=bottom, color=color, label=name,
               edgecolor="white", linewidth=1.0)
        for xi, b, v in zip(x, bottom, values):
            if v >= 6:                                   # label only segments with room
                ax.text(xi, b + v / 2, f"{v:.1f}%", ha="center", va="center",
                        fontsize=8, color=ink)
        bottom += values
    ax.set_xticks(x, data.label)
    ax.set_ylabel("Share of answers (directed stars)")
    percent_axis(ax, axis="y")
    ax.legend(ncol=3, loc="lower left", bbox_to_anchor=(0, 1.0), handlelength=1.0)
    save(fig, "fig_star_answers")


if __name__ == "__main__":
    fig_en_avg_edge_count()
    fig_layout_consistency()
    fig_layout_consistency_family()
    fig_layout_by_condition()
    fig_arrowheads()
    fig_star_answers()

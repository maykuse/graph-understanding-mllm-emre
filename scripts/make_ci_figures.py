"""Bar charts of Chapter 5 with 95% confidence intervals as error bars.

New files next to the old ones (the old figures are not touched):
    fig_layout_by_condition_ci, fig_arrowheads_ci, fig_prompts_full_ci

Intervals as in compute_statistics.py:
    - one image per graph (a single layout):  Wilson interval
    - three layouts per graph:                bootstrap that resamples whole graphs

Also prints the paired tests (difference, 95% CI, clustered McNemar p) that the
text refers to.

Usage:
    python scripts/make_ci_figures.py
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import compute_statistics as cs
from make_thesis_figures import (AQUA, BLUE, FAMILY_NAMES, LAYOUT_COLORS, MUTED, NAMES,
                                 TEXT2, WIDTH, bars, load, percent_axis, save)

ERR = dict(ecolor="#3d3d3d", elinewidth=0.8, capsize=2.2, capthick=0.8)


def interval(frame):
    """Accuracy and 95% CI (in %) of one bar."""
    correct = frame.correct.astype(bool)
    if frame.graph_id.is_unique:
        low, high = cs.wilson_interval(correct)
    else:
        low, high = cs.cluster_bootstrap(correct, frame.graph_id)
    return 100 * correct.mean(), 100 * low, 100 * high


def ci_bars(ax, xs, frames, width, color, label=None, ink=TEXT2, decimals=0):
    """Bars with error bars; the value is written just above the upper end of the interval."""
    stats = np.array([interval(f) for f in frames])
    acc, low, high = stats.T
    bars(ax, xs, acc, width, color, label=label)
    ax.errorbar(xs, acc, yerr=[acc - low, high - acc], fmt="none", zorder=3, **ERR)
    for x, a, h in zip(xs, acc, high):
        ax.annotate(f"{a:.{decimals}f}", (x, h), xytext=(0, 1.5), textcoords="offset points",
                    ha="center", va="bottom", fontsize=6.5, color=ink)
    return stats


def paired(name, x, y, keys=("graph_id", "layout")):
    """Difference y - x on the same images, its graph-bootstrap CI and the McNemar p-value."""
    p = cs.make_pairs(x.assign(correct=x.correct.astype(bool)),
                      y.assign(correct=y.correct.astype(bool)), list(keys))
    diff = p.y.astype(int) - p.x.astype(int)
    low, high = cs.cluster_bootstrap(diff, p.graph_id)
    only_x, only_y = int((p.x & ~p.y).sum()), int((~p.x & p.y).sum())
    pval = cs.clustered_mcnemar(p) if not p.graph_id.is_unique else cs.exact_mcnemar(only_x, only_y)
    print(f"{name:45s} n={len(p):5d}  {100*p.x.mean():5.1f} -> {100*p.y.mean():5.1f}  "
          f"diff {100*diff.mean():+5.1f} [{100*low:+5.1f}, {100*high:+5.1f}]  "
          f"only {only_x:4d} vs {only_y:4d}  p={pval:.2g}")


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def fig_layout_by_condition_ci():
    conditions = list("ABCDE")
    layouts = ["fdp", "neato", "sfdp"]
    data = {c: load(f"readability/{c}") for c in conditions}

    fig, ax = plt.subplots(figsize=(WIDTH, 3.3))
    x = np.arange(len(conditions))
    w = 0.26
    for i, layout in enumerate(layouts):
        frames = [data[c][data[c].layout == layout] for c in conditions]
        ci_bars(ax, x + (i - 1) * w, frames, w, LAYOUT_COLORS[layout], label=layout, decimals=1)
    ax.set_xticks(x, [NAMES[c] for c in conditions])
    ax.set_xlabel("Drawing condition")
    ax.set_ylabel("Edge-count accuracy (EN)")
    percent_axis(ax, axis="y")
    ax.set_ylim(0, 80)
    ax.set_yticks(range(0, 81, 20))
    ax.legend(ncol=3, loc="lower left", bbox_to_anchor=(0, 1.0), handlelength=1.0)
    save(fig, "fig_layout_by_condition_ci")

    print("\nLayouts within each condition (same graphs, one image per graph):")
    for c in conditions:
        d = data[c]
        for a, b in [("fdp", "neato"), ("fdp", "sfdp"), ("neato", "sfdp")]:
            paired(f"{NAMES[c]}: {a} -> {b}", d[d.layout == a], d[d.layout == b], keys=("graph_id",))


def fig_arrowheads_ci():
    b = load("readability/B")
    m = load("followup/fu17_full_no_arrowheads")
    n = load("followup/fu26_full_big_arrows")
    order = ["ba", "er", "sbm", "sfn", "star"]

    def per_family(frame):
        return [frame[frame.family == f] for f in order] + [frame]

    bd, bu = b[b.direction == "directed"], b[b.direction == "undirected"]
    labels = [FAMILY_NAMES[f] for f in order] + ["All"]
    fig, ax = plt.subplots(figsize=(WIDTH, 3.3))
    x = np.arange(len(labels)).astype(float)
    x[-1] += 0.35
    w = 0.27
    series = [(bd, MUTED, "Directed, Readable (with arrowheads)"),
              (m, BLUE, "Directed, No-Arrows"),
              (bu, AQUA, "Undirected, Readable")]
    for i, (frame, color, name) in enumerate(series):
        ci_bars(ax, x + (i - 1) * w, per_family(frame), w, color, label=name)
    ax.set_xticks(x, labels)
    ax.set_ylabel("Edge-count accuracy (EN)")
    percent_axis(ax, axis="y")
    ax.set_ylim(0, 105)
    ax.legend(ncol=3, loc="lower left", bbox_to_anchor=(0, 1.0), handlelength=1.0,
              columnspacing=1.2)
    save(fig, "fig_arrowheads_ci")

    print("\nArrowheads (directed graphs, same images):")
    for f in order + ["all"]:
        sel = (lambda d: d) if f == "all" else (lambda d, f=f: d[d.family == f])
        paired(f"Readable -> No-Arrows, {f}", sel(bd), sel(m))
    for f in order + ["all"]:
        sel = (lambda d: d) if f == "all" else (lambda d, f=f: d[d.family == f])
        paired(f"Readable -> Big-Arrows, {f}", sel(bd), sel(n))
    paired("Big-Arrows -> No-Arrows, all", n, m)


def fig_prompts_full_ci():
    from make_extra_figures import PROMPTS
    families = ["ba", "sbm", "er", "sfn", "star"]
    groups = [FAMILY_NAMES[f] for f in families] + ["Directed", "Undirected", "All"]
    x = np.arange(len(groups)).astype(float)
    x[5:] += 0.4
    x[7:] += 0.4

    def subsets(frame):
        return ([frame[frame.family == f] for f in families]
                + [frame[frame.direction == "directed"], frame[frame.direction == "undirected"], frame])

    fig, axes = plt.subplots(2, 1, figsize=(WIDTH, 4.8), sharex=True)
    for ax, (plain, prompt, title, plain_name, prompt_name, color) in zip(axes, PROMPTS):
        w = 0.38
        for offset, folder, c, name in [(-w / 2, plain, MUTED, plain_name),
                                        (w / 2, prompt, color, prompt_name)]:
            ci_bars(ax, x + offset, subsets(load(folder)), w, c, name)
        ax.set_title(title)
        percent_axis(ax)
        ax.set_ylim(0, 110)
        ax.set_yticks(range(0, 101, 20))
        ax.set_ylabel("Edge-count accuracy")
        ax.legend(ncol=2, loc="upper right", bbox_to_anchor=(1.0, 1.16), handlelength=1.0)
    axes[1].set_xticks(x, groups)
    fig.tight_layout(h_pad=1.5)
    save(fig, "fig_prompts_full_ci")

    print("\nPrompts (same images):")
    for plain, prompt, title, *_ in PROMPTS:
        p, q = load(plain), load(prompt)
        for f in families:
            paired(f"{title}, {f}", p[p.family == f], q[q.family == f])
        for d in ["directed", "undirected"]:
            paired(f"{title}, {d}", p[p.direction == d], q[q.direction == d])
        paired(f"{title}, all", p, q)
    paired("Numbered single pass vs Label-anchored list",
           load(PROMPTS[0][1]), load(PROMPTS[1][1]))


if __name__ == "__main__":
    fig_layout_by_condition_ci()
    fig_arrowheads_ci()
    fig_prompts_full_ci()

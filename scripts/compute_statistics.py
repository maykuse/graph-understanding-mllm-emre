"""95% confidence intervals and paired tests for the edge-counting (EN) results (Section 4.8).

Usage:
    python scripts/compute_statistics.py

Only reads the saved scored_responses.csv files; it never queries a model.
Run evaluate_experiment.py (and evaluate_vgcure.py for the VGCure run) first.

Accuracy intervals (95%)
    - one image per graph (one layout):  Wilson interval
    - three layouts per graph:           bootstrap that resamples whole graphs (10,000 times),
                                         because the three drawings of a graph are not independent

Paired tests (the same image in both conditions; layout comparisons: the same graph)
    only_x / only_y   images answered correctly only in x / only in y
    p_exact           two-sided exact McNemar test; treats all pairs as independent
    p_clustered       clustered McNemar test (Durkalski et al., 2003) with the graph as
                      cluster; only when a graph contributes several images (three layouts)
    p                 the p-value reported in the thesis: p_clustered if available, else p_exact
    diff_pp           accuracy of y minus accuracy of x in percentage points, with a
                      95% bootstrap interval that resamples whole graphs

Writes to results/statistics/:
    accuracy_ci.csv    one row per condition (run) and subset
    paired_tests.csv   one row per comparison (the comparisons reported in Chapter 5)
"""

import numpy as np
import pandas as pd
from scipy.stats import binomtest, chi2

from graph_mllm.paths import RESULTS_DIR

OUT = RESULTS_DIR / "statistics"
SEED = 42
BOOTSTRAPS = 10_000

# ---------------------------------------------------------------------------
# What is compared
# ---------------------------------------------------------------------------

# Name -> (result folder, condition letter inside the file)
SOURCES = {
    # Drawing conditions (Section 5.3)
    "Default": ("readability/A", "A"),
    "Readable": ("readability/B", "B"),
    "No-Edge-Labels": ("readability/C", "C"),
    "Letters": ("readability/D", "D"),
    "Letters-No-Edge-Labels": ("readability/E", "E"),
    # Edge-label, arrowhead and star conditions (Section 5.4)
    "Same-Edge-Label": ("followup/fu21_full_edge_label_text", "F"),
    "Numbered-Edges": ("followup/fu21_full_edge_label_text", "G"),
    "No-Arrows": ("followup/fu17_full_no_arrowheads", "M"),
    "Big-Arrows": ("followup/fu26_full_big_arrows", "N"),
    "Hub-Last": ("followup/fu16_full_hub_last", "O"),
    "Isolated": ("followup/fu25_full_isolated_node", "I"),
    # Edge list and reasoning mode on Subset-300 (Sections 5.5, 5.6)
    "No-Edge-Labels, edge list": ("followup/fu3_prompt_edge_list", "C"),
    "No-Edge-Labels, reasoning": ("followup/fu5_thinking", "C"),
    "No-Edge-Labels, edge list + reasoning": ("followup/fu9_thinking_edge_list", "C"),
    "Readable directed, edge list": ("followup/fu8_edge_list_directed_B", "B"),
    "Readable directed, reasoning": ("followup/fu7_thinking_directed_B", "B"),
    "Readable directed stars, edge list": ("followup/fu23_edge_list_directed_B_stars", "B"),
    # Prompts (Section 5.7)
    "No-Edge-Labels, numbered single pass (Subset-300)": ("followup/fu10_prompt_numbered_pass", "C"),
    "Readable, label-anchored list (Subset-300)": ("followup/fu11_prompt_label_list", "B"),
    "No-Edge-Labels, numbered single pass": ("followup/fu18_full_numbered_pass", "C"),
    "Readable, label-anchored list": ("followup/fu19_full_label_list", "B"),
    "Readable stars, topology prompt": ("followup/fu24_topology_prompt_stars", "B"),
    # Official VGCure images, Official-300 (Section 5.7)
    "Official-300, plain question": ("followup/fu13_official_plain", "official"),
    "Official-300, numbered single pass": ("followup/fu14_official_numbered_pass", "official"),
    "Official-300, label-anchored list": ("followup/fu15_official_label_list", "official"),
}
VGCURE_PROMPT = "Official-300, official VGCure prompt"  # from the full VGCure run, see load_vgcure_prompt


def graph_index(d):
    return d["graph_id"].str.rsplit("_", n=1).str[1].astype(int)


SUBSETS = {
    "all": lambda d: d["direction"].notna(),
    "directed": lambda d: d["direction"] == "directed",
    "undirected": lambda d: d["direction"] == "undirected",
    "directed stars": lambda d: (d["family"] == "star") & (d["direction"] == "directed"),
    "directed ER": lambda d: (d["family"] == "er") & (d["direction"] == "directed"),
    # Graphs outside Subset-300 (graph index >= 30), never used to design the prompts
    "held-out graphs": lambda d: graph_index(d) >= 30,
}

# Group -> list of (x, y, subsets): the comparisons reported in Chapter 5 and Appendix B.
COMPARISONS = {
    "drawing conditions": [
        ("Default", "Readable", ["all"]),
        ("Readable", "No-Edge-Labels", ["all", "directed"]),
        ("Readable", "Letters", ["all"]),
    ],
    "edge labels": [
        ("Readable", "Same-Edge-Label", ["all"]),
        ("No-Edge-Labels", "Same-Edge-Label", ["all"]),
        ("Readable", "Numbered-Edges", ["all"]),
    ],
    "arrowheads": [
        ("Readable", "No-Arrows", ["directed", "directed stars", "directed ER"]),
        ("Readable", "Big-Arrows", ["directed"]),
    ],
    "stars": [
        ("Readable", "Hub-Last", ["directed stars"]),
        ("Readable", "Isolated", ["directed stars"]),
    ],
    "prompts (full sample)": [
        ("No-Edge-Labels", "No-Edge-Labels, numbered single pass", ["all"]),
        ("Readable", "Readable, label-anchored list", ["all"]),
        ("No-Edge-Labels, numbered single pass", "Readable, label-anchored list", ["all"]),
    ],
    "official images": [
        (VGCURE_PROMPT, "Official-300, plain question", ["all", "directed stars"]),
    ],
}
# Layout comparison within each drawing condition (group "layouts", same graphs).
LAYOUT_CONDITIONS = ["Default", "Readable", "No-Edge-Labels", "Letters", "Letters-No-Edge-Labels"]
LAYOUT_PAIRS = [("fdp", "neato"), ("fdp", "sfdp"), ("neato", "sfdp")]

COLUMNS = ["graph_id", "layout", "family", "direction", "correct"]


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_source(folder, condition):
    """EN answers of one condition, one row per image."""
    data = pd.read_csv(RESULTS_DIR / folder / "scored_responses.csv", low_memory=False)
    data = data[(data["task_short"] == "EN") & (data["condition"] == condition)]
    if data.empty:
        raise ValueError(f"No EN answers for condition {condition} in {folder}")
    return data


def load_vgcure_prompt():
    """Answers of the full VGCure run (official prompt) on the 300 official subset images.

    The subset has its own graph_id; family, direction and official_id identify the image.
    """
    subset = load_source(*SOURCES["Official-300, plain question"])
    full = pd.read_csv(RESULTS_DIR / "vgcure_qwen38_full/scored_responses.csv", low_memory=False)
    full = full[full["task_short"] == "EN"]
    full = full[["structure", "direction", "graph_id", "correct"]].rename(
        columns={"structure": "family", "graph_id": "official_id"})
    merged = subset.drop(columns="correct").merge(
        full, on=["family", "direction", "official_id"], validate="one_to_one")
    if len(merged) != len(subset):
        raise ValueError("Some official subset images are missing in the full VGCure run")
    return merged


def load_all():
    data = {name: load_source(*source) for name, source in SOURCES.items()}
    data[VGCURE_PROMPT] = load_vgcure_prompt()
    return {name: d[COLUMNS].assign(correct=d["correct"].astype(bool)) for name, d in data.items()}


def make_pairs(x, y, keys):
    """One row per pair with columns graph_id, x, y (correct or not).

    Stops if an answer of the smaller condition has no partner: missing pairs
    would silently change the comparison.
    """
    pairs = x[[*keys, "correct"]].merge(y[[*keys, "correct"]], on=keys,
                                        suffixes=("_x", "_y"), validate="one_to_one")
    if len(pairs) == 0 or len(pairs) != min(len(x), len(y)):
        raise ValueError(f"Only {len(pairs)} pairs for {len(x)} and {len(y)} answers")
    return pairs.rename(columns={"correct_x": "x", "correct_y": "y"})


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def wilson_interval(correct):
    interval = binomtest(int(correct.sum()), len(correct)).proportion_ci(0.95, method="wilson")
    return interval.low, interval.high


def cluster_bootstrap(values, clusters):
    """95% percentile interval of the mean of `values`, resampling whole clusters."""
    groups = pd.DataFrame({"v": np.asarray(values, float), "c": np.asarray(clusters)}) \
        .groupby("c")["v"].agg(["sum", "count"])
    sums, counts = groups["sum"].to_numpy(), groups["count"].to_numpy()
    rng = np.random.default_rng(SEED)  # new generator per call: results don't depend on order
    means = np.empty(BOOTSTRAPS)
    for i in range(BOOTSTRAPS):
        sample = rng.integers(0, len(sums), len(sums))
        means[i] = sums[sample].sum() / counts[sample].sum()
    return tuple(np.percentile(means, [2.5, 97.5]))


def exact_mcnemar(only_x, only_y):
    """Two-sided exact McNemar test: are the discordant pairs split 50:50?"""
    total = only_x + only_y
    return 1.0 if total == 0 else binomtest(only_x, total, 0.5).pvalue


def clustered_mcnemar(pairs):
    """Clustered McNemar test (Durkalski et al., 2003).

    d_k = (only_y - only_x) / number of pairs in graph k
    statistic = (sum of d_k)^2 / (sum of d_k^2), chi-squared with 1 degree of freedom
    """
    d = (pairs["y"].astype(int) - pairs["x"].astype(int)).groupby(pairs["graph_id"]).mean()
    total = (d ** 2).sum()
    return 1.0 if total == 0 else chi2.sf(d.sum() ** 2 / total, 1)


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------

def accuracy_row(name, layout, subset, data):
    clustered = data["graph_id"].duplicated().any()
    low, high = (cluster_bootstrap(data["correct"], data["graph_id"]) if clustered
                 else wilson_interval(data["correct"]))
    return {"condition": name, "layout": layout, "subset": subset, "images": len(data),
            "graphs": data["graph_id"].nunique(), "accuracy": data["correct"].mean() * 100,
            "ci_low": low * 100, "ci_high": high * 100,
            "ci_method": "graph bootstrap" if clustered else "Wilson"}


def accuracy_table(data):
    rows = []
    for name, d in data.items():
        for subset, select in SUBSETS.items():
            part = d[select(d)]
            if len(part):
                rows.append(accuracy_row(name, "all available", subset, part))
        if d["layout"].nunique() > 1:
            for layout, part in d.groupby("layout"):
                rows.append(accuracy_row(name, layout, "all", part))
    return pd.DataFrame(rows).round(2)


def test_row(group, x, y, subset, pairs):
    only_x = int((pairs["x"] & ~pairs["y"]).sum())
    only_y = int((~pairs["x"] & pairs["y"]).sum())
    clustered = pairs["graph_id"].duplicated().any()
    p_exact = exact_mcnemar(only_x, only_y)
    p_clustered = clustered_mcnemar(pairs) if clustered else float("nan")
    difference = pairs["y"].astype(int) - pairs["x"].astype(int)
    low, high = cluster_bootstrap(difference, pairs["graph_id"])
    return {"group": group, "x": x, "y": y, "subset": subset, "pairs": len(pairs),
            "graphs": pairs["graph_id"].nunique(),
            "acc_x": round(pairs["x"].mean() * 100, 2), "acc_y": round(pairs["y"].mean() * 100, 2),
            "diff_pp": round(difference.mean() * 100, 2),
            "diff_ci_low": round(low * 100, 2), "diff_ci_high": round(high * 100, 2),
            "only_x": only_x, "only_y": only_y, "p_exact": p_exact,
            "p_clustered": p_clustered, "p": p_clustered if clustered else p_exact}


def test_table(data):
    rows = []
    for group, comparisons in COMPARISONS.items():
        for x, y, subsets in comparisons:
            for subset in subsets:
                part_x, part_y = (d[SUBSETS[subset](d)] for d in (data[x], data[y]))
                rows.append(test_row(group, x, y, subset,
                                     make_pairs(part_x, part_y, ["graph_id", "layout"])))
    for condition in LAYOUT_CONDITIONS:
        d = data[condition]
        for a, b in LAYOUT_PAIRS:
            pairs = make_pairs(d[d["layout"] == a], d[d["layout"] == b], ["graph_id"])
            rows.append(test_row("layouts", f"{condition} {a}", f"{condition} {b}", "all", pairs))

    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data = load_all()

    accuracy = accuracy_table(data)
    accuracy.to_csv(OUT / "accuracy_ci.csv", index=False)

    tests = test_table(data)
    tests.to_csv(OUT / "paired_tests.csv", index=False)  # p-values are saved unrounded

    shown = ["x", "y", "subset", "pairs", "diff_pp", "diff_ci_low", "diff_ci_high",
             "only_x", "only_y", "p"]
    for group, part in tests.groupby("group", sort=False):
        print(f"\n{group}")
        print(part[shown].to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    print(f"\n{len(accuracy)} accuracy rows and {len(tests)} tests written to {OUT}")


if __name__ == "__main__":
    main()

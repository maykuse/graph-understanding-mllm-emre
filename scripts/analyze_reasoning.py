"""Which reasoning behaviours go with correct edge counts? (thinking runs fu5, fu7, fu9)

Usage:
    python scripts/analyze_reasoning.py

Wrong answers cluster on large graphs, and large graphs also produce longer traces
with more rechecking. A plain correct-vs-wrong comparison would therefore mostly
measure graph size. Every comparison here is stratified by run, edge range
(<10, 10-20, >20), family and direction, and combined with the Mantel-Haenszel odds ratio (MH OR):
    MH OR > 1  -> traces WITH the feature are more often correct
    MH OR < 1  -> traces with the feature are more often wrong

Part 1  Strategy features coded with regular expressions (listing style, numbering,
        verification, rechecking, hedging, star formula, ...).
Part 2  Word n-grams (1-3) present in at least 5% of traces, ranked by MH OR.

Writes to results/followup/reasoning_analysis/:
    trace_features.csv   one row per trace with all features
    strategy_table.csv   per feature: share of traces, accuracy with / without, MH OR, p
    ngram_table.csv      per n-gram: same columns
"""

import re
from collections import Counter

import pandas as pd
from scipy.stats import chi2

from graph_mllm.paths import PROJECT_ROOT

RUNS = {  # run folder -> short name
    "fu5_thinking": "think_C",
    "fu7_thinking_directed_B": "think_B_directed",
    "fu9_thinking_edge_list": "think_edgelist_C",
}
OUT = PROJECT_ROOT / "results/followup/reasoning_analysis"

# Part 1: strategy features. Each is a regex searched in the lower-cased trace.
FEATURES = {
    # How the edges are collected
    "node_by_node": r"\bfrom e\d+\s*:|\be\d+\s*:\s*(arrow|edge|out|conn)|outgoing",
    "arrow_notation": r"e\d+\s*(->|→)\s*e\d+",
    "pair_notation": r"\(\s*e\d+\s*,\s*e\d+\s*\)",
    "reads_edge_labels": r"\br\d+\b",
    "numbered_list": r"\(\d+\)\s*$|^\s*\d+[.)]\s",
    # Verification steps
    "degree_check": r"in-?degree|out-?degree|sum of (the )?degrees|degree sum|arrowheads at",
    "per_node_check": r"check each (node|peripheral|leaf)|each (leaf|peripheral node) has",
    "star_formula": r"n\s*-\s*1|star graph",
    # Rechecking and doubt
    "double_check": r"double[- ]check|let me (re)?check|re-?check|verify",
    "recount": r"recount|count again|count them again|let me count again",
    "wait": r"\bwait\b",
    "missing": r"\bmissing\b|\bmissed\b",
    "hedging": r"\bmaybe\b|\bperhaps\b|\bmight\b|\bunclear\b|hard to (see|tell)|not sure",
    "actually": r"\bactually\b",
    "hidden_overlap": r"overlap|hidden|behind|crossing|cross(es)? over",
}


def load_traces():
    frames = []
    for folder, name in RUNS.items():
        d = pd.read_json(PROJECT_ROOT / "results/followup" / folder / "responses.jsonl", lines=True)
        d = d[d["error"].isna()].drop_duplicates("query_id", keep="last")
        scored = pd.read_csv(PROJECT_ROOT / "results/followup" / folder / "scored_responses.csv")
        d = d.merge(scored[["query_id", "correct", "signed_error"]], on="query_id")
        frames.append(d.assign(run=name))
    t = pd.concat(frames, ignore_index=True)
    t["trace"] = t["reasoning"].fillna("").str.lower()
    t["edge_range"] = pd.cut(t["num_edges"], [-1, 9, 20, 1000], labels=["<10", "10-20", ">20"])
    # Strata: same run, edge range, family and direction (family alone changes the wording,
    # e.g. "central node" only appears for stars).
    t["stratum"] = (t["run"] + "|" + t["edge_range"].astype(str) + "|" + t["family"]
                    + "|" + t["direction"])
    t["trace_chars"] = t["trace"].str.len()
    return t


def mantel_haenszel(has, correct, stratum):
    """MH odds ratio of being correct with vs without the feature, and CMH p-value."""
    num = den = a_sum = e_sum = v_sum = 0.0
    for _, g in pd.DataFrame({"h": has, "c": correct, "s": stratum}).groupby("s"):
        a = ((g.h) & (g.c)).sum(); b = ((g.h) & (~g.c)).sum()       # with feature
        c = ((~g.h) & (g.c)).sum(); d = ((~g.h) & (~g.c)).sum()     # without
        n = a + b + c + d
        if n < 2 or (a + b) == 0 or (c + d) == 0 or (a + c) == 0 or (b + d) == 0:
            continue  # stratum without variation carries no information
        num += a * d / n; den += b * c / n
        a_sum += a; e_sum += (a + b) * (a + c) / n
        v_sum += (a + b) * (c + d) * (a + c) * (b + d) / (n * n * (n - 1))
    odds = (num + 0.5) / (den + 0.5)                                 # smoothed
    p = chi2.sf((abs(a_sum - e_sum) - 0.5) ** 2 / v_sum, 1) if v_sum > 0 else 1.0
    return odds, p


def summarize(t, flags):
    rows = []
    for name, has in flags.items():
        odds, p = mantel_haenszel(has, t["correct"], t["stratum"])
        rows.append({"feature": name, "share_pct": has.mean() * 100,
                     "acc_with": t.loc[has, "correct"].mean() * 100,
                     "acc_without": t.loc[~has, "correct"].mean() * 100,
                     "mh_odds_ratio": odds, "p": p})
    return pd.DataFrame(rows).sort_values("mh_odds_ratio").round(3)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t = load_traces()
    print(f"{len(t)} traces, {(~t['correct']).sum()} wrong")

    # Part 1: strategies. Counts of rechecking words are also kept as numbers.
    flags = {name: t["trace"].str.contains(re.compile(rx, re.M)) for name, rx in FEATURES.items()}
    for name in ["double_check", "recount", "wait"]:
        t[name + "_n"] = t["trace"].str.count(FEATURES[name])
    flags["long_trace_top_third"] = t["trace_chars"] > t.groupby("stratum")["trace_chars"].transform(
        lambda s: s.quantile(2 / 3))
    for name, has in flags.items():
        t[name] = has
    strategies = summarize(t, flags)
    strategies.to_csv(OUT / "strategy_table.csv", index=False)
    print("\nStrategies (stratified by run x edge range x family x direction):")
    print(strategies.to_string(index=False))

    # Part 2: n-grams on words (node/label names collapsed to E#/R#, numbers to #).
    def tokens(text):
        text = re.sub(r"\be\d+\b", " e# ", text)
        text = re.sub(r"\br\d+\b", " r# ", text)
        text = re.sub(r"\d+", " # ", text)
        return re.findall(r"[a-z#]+|->", text)

    docs = []
    for text in t["trace"]:
        words = tokens(text)
        grams = set()
        for n in (1, 2, 3):
            grams.update(" ".join(words[i:i + n]) for i in range(len(words) - n + 1))
        docs.append(grams)
    counts = Counter(g for doc in docs for g in doc)
    keep = [g for g, c in counts.items() if 0.05 * len(t) <= c <= 0.95 * len(t)]
    ngram_flags = {g: pd.Series([g in doc for doc in docs], index=t.index) for g in keep}
    ngrams = summarize(t, ngram_flags)
    ngrams = ngrams[ngrams["p"] < 0.01]
    ngrams.to_csv(OUT / "ngram_table.csv", index=False)
    print(f"\n{len(ngrams)} n-grams with p < 0.01 (of {len(keep)} tested). Most linked to WRONG:")
    print(ngrams.head(20).to_string(index=False))
    print("\nMost linked to CORRECT:")
    print(ngrams.tail(20).iloc[::-1].to_string(index=False))

    t.drop(columns=["trace", "reasoning", "raw_response", "prompt"], errors="ignore") \
        .to_csv(OUT / "trace_features.csv", index=False)
    print(f"\nWritten to {OUT}")


if __name__ == "__main__":
    main()

"""Counting strategies, recounting and star reasoning in the thinking traces (fu5, fu7, fu9).

Usage:
    python scripts/analyze_reasoning_strategies.py

Builds on analyze_reasoning.py (same 750 traces, same strata: run x edge range x family x
direction, Mantel-Haenszel odds ratio). Adds:

Part 1  Counting strategies, coded with regular expressions (a trace can use several):
        edge enumeration, node-based, spatial traversal, degree-based, topology-based,
        label-based, verification (recount / double check).
Part 2  Edges written in the trace ("E1 -> E2", "(E1, E2)") compared with the true edges:
        does the trace name every edge, and does the final answer match the trace?
Part 4  Star graphs: topology recognition, n - 1, labels, arrow-by-arrow enumeration.
Part 5  Random trace excerpts per strategy, for a manual check of the regular expressions.

Writes to results/followup/reasoning_analysis/:
    counting_strategies.csv, trace_edges.csv, star_reasoning.csv,
    strategy_samples.txt
"""

import json
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from analyze_reasoning import OUT, load_traces, mantel_haenszel  # noqa: E402

from graph_mllm.paths import PROJECT_ROOT  # noqa: E402

GRAPHS = PROJECT_ROOT / "data/generated/vgcure_style/graphs.jsonl"

# An edge written in the trace: arrow or pair notation anywhere, and "E1 to E2" / "E1 - E2" only as
# a list item at the start of a line (in running text "E1 to E8" often names a range of nodes).
EDGE = re.compile(r"\be(\d+)\s*(?:->|→|—>|-->)\s*e(\d+)\b|\(\s*e(\d+)\s*,\s*e(\d+)\s*\)|"
                  r"^\s*(?:[-*•]|\d+[.)])?\s*e(\d+)\s*(?:to|-|–|—)\s*e(\d+)\b", re.M)

STRATEGIES = {
    "edge_enumeration": None,  # filled from Part 2: at least 3 edges written in the trace
    "node_based": r"\bfrom e\d+\s*:|^\s*-?\s*e\d+\s*:|incoming (from|arrows)|outgoing|"
                  r"edges? (from|of|at) (node )?e\d+|e\d+ (connects|is connected) to",
    "spatial_traversal": r"going (down|up|left|right)|(down|up)[- ]?(left|right)|"
                         r"(left|right) to e\d+|to the (left|right)|\b(top|bottom|upper|lower)\b",
    "degree_based": r"in-?degree|out-?degree|sum of (the )?degrees|degree sum|"
                    r"total (incoming|outgoing)|sum (of )?(incoming|outgoing)",
    "topology_based": r"star graph|\bstar\b|central node|\bcenter\b|\bhub\b|\bleaf\b|\bleaves\b|"
                      r"\bn\s*-\s*1\b|nodes? minus (one|1)|\btree\b",
    "label_based": r"labels? (go|run|goes|runs) (up )?to|highest label|largest label|"
                   r"labeled (from )?e1 (to|through)|e1 (through|to) e\d+ (so|means|gives)|"
                   r"\bedge labels?\b",
    "recount": r"recount|count again|count them again|re-?count",
    "double_check": r"double[- ]check|let me (re)?check|re-?check|verify",
    # Explicit revision of an edge or a count (manual check of 14 traces: 11 real revisions,
    # 3 false hits of the form "no other arrows i missed").
    "revision": r"\bactually\b|\bi missed\b|missed (one|an edge|an arrow|that)|\bforgot\b|"
                r"as (a )?(new|another|separate) edge|\bso add\b|\bremove\b|\bmistake\b|"
                r"\bcorrection\b|\bwrongly\b|\bdouble[- ]counted\b|\bnot \d+\b|\bwait\b",
}



def trace_edges(text):
    pairs = set()
    for m in EDGE.finditer(text):
        a, b = next((m.group(i), m.group(i + 1)) for i in (1, 3, 5) if m.group(i))
        if a != b:
            pairs.add(frozenset((int(a), int(b))))
    return pairs


def summarize(t, flags):
    rows = []
    for name, has in flags.items():
        odds, p = mantel_haenszel(has, t["correct"], t["stratum"])
        rows.append({"strategy": name, "traces": int(has.sum()),
                     "share_pct": has.mean() * 100,
                     "acc_when_used": t.loc[has, "correct"].mean() * 100,
                     "acc_when_not": t.loc[~has, "correct"].mean() * 100,
                     "share_of_wrong_pct": has[~t["correct"]].mean() * 100,
                     "mh_odds_ratio": odds, "p": p})
    return pd.DataFrame(rows).round(2)


def main():
    t = load_traces()
    with open(GRAPHS, encoding="utf-8") as f:
        graphs = {g["graph_id"]: g for g in map(json.loads, f)}
    print(f"{len(t)} traces, {(~t['correct']).sum()} wrong")

    # ---- Part 2: edges written in the trace
    rows = []
    for _, r in t.iterrows():
        g = graphs[r["graph_id"]]
        true = {frozenset((int(u[1:]), int(v[1:]))) for u, v, _ in g["edges"]}
        found = trace_edges(r["trace"])
        rows.append({"n_found": len(found), "named_all": true <= found,
                     "invented": len(found - true), "missed": len(true - found),
                     "trace_exact": found == true})
    e = pd.DataFrame(rows, index=t.index)
    t = t.join(e)
    t["parsed_num"] = t["num_edges"] + t["signed_error"]
    t["parsed"] = t["parsed_num"]

    # ---- Part 1: strategies
    flags = {}
    for name, rx in STRATEGIES.items():
        if rx is None:
            flags[name] = t["n_found"] >= 3
        else:
            flags[name] = t["trace"].str.contains(re.compile(rx, re.M))
    for name, has in flags.items():
        t["s_" + name] = has
    strat = summarize(t, flags)
    strat.to_csv(OUT / "counting_strategies.csv", index=False)
    print("\nPart 1  counting strategies (all 750 traces):")
    print(strat.to_string(index=False))
    print("\nstrategies per trace:", t[[c for c in t if c.startswith("s_")]].sum(axis=1)
          .value_counts().sort_index().to_dict())

    # ---- Part 2 summary
    enum = t[t["n_found"] >= 3]
    print(f"\nPart 2  traces that write >=3 edges: {len(enum)} of {len(t)}")
    grp = enum.groupby("correct")[["trace_exact", "named_all", "missed", "invented"]].mean().round(3)
    print(grp.to_string())
    wrong = enum[~enum["correct"]]
    exact_wrong = wrong[wrong["trace_exact"]]
    print(f"wrong answers with >=3 written edges: {len(wrong)}; "
          f"of these, the trace names exactly the true edges: {len(exact_wrong)}")
    print("by run:", wrong.groupby("run")["trace_exact"].agg(["sum", "count"]).to_dict("index"))
    print("by edge range (wrong):",
          wrong.groupby("edge_range", observed=True)["trace_exact"].agg(["sum", "count"])
          .to_dict("index"))
    t[["query_id", "run", "graph_id", "family", "direction", "num_edges", "correct", "parsed",
       "n_found", "named_all", "missed", "invented", "trace_exact"]] \
        .to_csv(OUT / "trace_edges.csv", index=False)

    # ---- Part 4: stars
    stars = t[t["family"] == "star"].copy()
    patt = {
        "names_star": r"star graph|\bstar\b",
        "central_node": r"central node|\bcenter\b|\bhub\b|\bcentral\b",
        "leaves": r"\bleaf\b|\bleaves\b|peripheral|outer nodes?",
        "n_minus_1": r"\bn\s*-\s*1\b|nodes? minus (one|1)|one less than",
        "counts_edge_labels": r"\d+ (edge )?labels|labels/edges|counting them: r\d+",
    }
    for k, rx in patt.items():
        stars[k] = stars["trace"].str.contains(re.compile(rx, re.M))

    # Leaf by leaf: every leaf gets its own statement, i.e. its own list item ("- e7 <- e1",
    # "3. e9 — r4 — e1", "- e2: arrowhead at e2"), an arrow ("e7 -> e1") or "e7 (arrow at e7)".
    def leaves_listed(r):
        hub = 1
        text = r["trace"]
        items = set()
        for line in re.findall(r"^\s*(?:[-*•]|\d+[.)])\s*(.*)$", text, re.M):
            items |= {int(x) for x in re.findall(r"\be(\d+)\b", line)}
        items |= {int(x) for x in re.findall(r"\be(\d+)\s*\((?:arrow|edge|incoming|outgoing|points)", text)}
        items |= {int(x) for p in trace_edges(text) for x in p}
        items |= {int(x) for x in re.findall(r"\be(\d+)\s*(?:←|<-)\s*e1\b", text)}
        return len(items - {hub})
    stars["n_leaves_listed"] = stars.apply(leaves_listed, axis=1)
    stars["leaf_by_leaf"] = stars["n_leaves_listed"] >= stars["num_edges"]
    # Counted as a group: the number of leaves is stated, and the edges are not gone through one by one.
    stars["group_count"] = stars["trace"].str.contains(
        r"\d+\s+(?:peripheral|leaf|leaves|outer|spokes?|surrounding)") & ~stars["leaf_by_leaf"]
    cols = list(patt) + ["leaf_by_leaf", "group_count", "correct"]
    sr = stars.groupby(["run", "direction"])[cols].mean().mul(100).round(1)
    sr["n"] = stars.groupby(["run", "direction"]).size()
    print("\nPart 4  stars (% of star traces):")
    print(sr.to_string())
    print("all stars:", stars[cols].mean().mul(100).round(1).to_dict(), "n =", len(stars))
    sr.to_csv(OUT / "star_reasoning.csv")
    use = stars[stars["n_minus_1"]]
    print(f"n-1 used in {len(use)} star traces")

    # ---- Part 5: excerpts for the manual check
    with open(OUT / "strategy_samples.txt", "w", encoding="utf-8") as f:
        for name, rx in STRATEGIES.items():
            if rx is None:
                continue
            sub = t[t["s_" + name]].sample(min(10, int(t["s_" + name].sum())), random_state=0)
            f.write(f"\n===== {name} =====\n")
            for _, r in sub.iterrows():
                m = re.search(rx, r["trace"], re.M)
                a = max(m.start() - 150, 0)
                f.write(f"[{r['query_id']} correct={r['correct']}] ..."
                        + r["trace"][a:m.end() + 150].replace("\n", " ") + "...\n")
    print(f"\nWritten to {OUT}")


if __name__ == "__main__":
    main()

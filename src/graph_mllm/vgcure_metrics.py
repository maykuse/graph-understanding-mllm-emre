"""Score model answers exactly like the official VGCure metrics script.

Source: VGCure/scripts/metrics_for_qwenvl_minigptv2_monkey_internvl.py
(function `understanding_metrics`). The parsing helpers below are ported
line by line, including their quirks, so our numbers are directly
comparable to the paper:

    QA  NNu, EN, DQ   accuracy (exact string match after number extraction)
    QA  NQ            F1 and Hits@1
    FC  all tasks     accuracy and macro F1 over the true + false claims

Known quirk of the official NQ metric: the gold answer is the *string*
"[E3, E5]", so (1) "E1" counts as correct if "E10" is in the gold string,
and (2) recall divides by the number of characters of that string, not the
number of gold nodes. This deflates the official NQ F1. We therefore also
report a corrected NQ score (set-based precision/recall and exact match).
"""

import re

import pandas as pd

# ---------------------------------------------------------------------------
# Parsing helpers, ported from the official script (same names and behaviour)
# ---------------------------------------------------------------------------

_WORD_NUMBERS = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
                 "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}


def extract_after_is_are(text):
    """Return the text after the last occurrence of 'is' or 'are'."""
    for i in range(len(text) - 1, -1, -1):
        if text[i:i + 2] == "is":
            return text[i + 2:].strip()
        if text[i:i + 3] == "are":
            return text[i + 3:].strip()
    return text


def remove_punctuation(text):
    if "via" in text:
        text = text.split("via", 1)[1]
    if "a neighbor of " in text:
        text = text.replace("a neighbor of ", "")
    return re.sub(r"[^\w\s]", "", text).strip()


def extract_content(text):
    """Content of the first [...] list; fallbacks as in the official script."""
    match = re.search(r"\[(.*?)\]", text)
    if match:
        return match.group(1)
    return text.split("[", 1)[1] if "[" in text else extract_after_is_are(text)


def extract_number_from_words(text):
    match = re.search(r"\b(?:is|are)\s+(\w+)", text)
    if match:
        return str(_WORD_NUMBERS.get(match.group(1).lower()))
    return text


def extract_number(text):
    """Turn sentences like 'There are 11 nodes' into '11' (official logic)."""
    if "is" in text or "are" in text:
        match = re.search(r"\b(?:is|are)\s+(\d+)", text)
        return match.group(1) if match else extract_number_from_words(text)
    match = re.search(r"has a degree of (\d+)", text)
    return match.group(1) if match else text


# ---------------------------------------------------------------------------
# Per-answer scoring
# ---------------------------------------------------------------------------

def score_number(prediction, expected):
    """NNu / EN / DQ: correct if the extracted number string equals the answer."""
    if not prediction.isdigit():
        prediction = extract_number(prediction)
    return {"parsed": prediction, "parse_ok": prediction.isdigit(),
            "correct": prediction == expected}


def score_directed_qa(prediction, expected):
    """DC as QA (not reported in the paper, kept for completeness)."""
    if prediction not in ("Yes", "No"):
        prediction = prediction.split(":", 1)[-1].strip()
    return {"parsed": prediction, "parse_ok": prediction in ("Yes", "No"),
            "correct": prediction == expected}


def score_neighbors(prediction, expected):
    """NQ: official precision/recall/Hits@1 plus corrected set-based scores."""
    # Official: take the list content, split on ", ", compare to the gold *string*.
    items = extract_content(prediction).replace(".", "").replace(" and ", ", ").split(", ")
    cleaned = [remove_punctuation(item) for item in items]
    hits = sum(item in expected for item in cleaned)

    # Corrected: compare sets of node names.
    gold_set = {node.strip() for node in expected.strip("[]").split(",") if node.strip()}
    pred_set = {item for item in cleaned if item}
    overlap = len(gold_set & pred_set)

    return {
        "parsed": ", ".join(cleaned),
        "parse_ok": bool(pred_set),
        "correct": pred_set == gold_set,                 # exact set match
        "nq_precision": hits / len(cleaned),              # official
        "nq_recall": hits / len(expected),                # official (divides by string length)
        "hits_at_1": float(cleaned[0] in expected),       # official
        "nq_precision_fixed": overlap / len(pred_set) if pred_set else 0.0,
        "nq_recall_fixed": overlap / len(gold_set) if gold_set else 0.0,
    }


def score_fact_check(prediction, label):
    """FC: map the answer to 1 (True) / 0 (False), official normalisation.

    Answers that cannot be mapped count as wrong (the official script assigns
    the opposite of the gold label).
    """
    if "is" in prediction:
        prediction = extract_after_is_are(prediction).replace(".", "").strip()
    if "Solution:" in prediction:
        prediction = prediction.split("Solution:", 1)[1].replace(".", "").strip()
    if "be" in prediction:
        prediction = remove_punctuation(prediction.split("be", 1)[1].replace(".", "")).strip()

    word = remove_punctuation(prediction)
    gold = 1 if label == "True" else 0
    if word.lower() in ("true", "yes") or word == "1":
        predicted, parse_ok = 1, True
    elif word.lower() == "false" or word == "0":
        predicted, parse_ok = 0, True
    else:
        predicted, parse_ok = 1 - gold, False
    return {"parsed": word, "parse_ok": parse_ok, "fc_gold": gold, "fc_pred": predicted,
            "correct": predicted == gold}


def score_row(row):
    """Score one response row; returns a dict of score columns."""
    # The official script strips the model output; None (no answer) becomes "".
    # An empty answer is stored as None (NaN after pandas) and is scored as wrong.
    raw = row["raw_response"]
    prediction = raw.strip() if isinstance(raw, str) else ""
    expected = row["expected"]

    if row["format"] != "qa":
        return score_fact_check(prediction, expected)
    if row["task"] == "neighbor_query":
        return score_neighbors(prediction, expected)
    if row["task"] == "directed_check":
        return score_directed_qa(prediction, expected)
    return score_number(prediction, expected)


# ---------------------------------------------------------------------------
# Aggregation into the paper's tables
# ---------------------------------------------------------------------------

def _f1(precision, recall):
    return 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)


def macro_f1(gold, predicted):
    """Mean F1 of the classes 1 (True) and 0 (False), as sklearn's average="macro"."""
    scores = []
    for cls in (0, 1):
        tp = sum(g == cls and p == cls for g, p in zip(gold, predicted))
        fp = sum(g != cls and p == cls for g, p in zip(gold, predicted))
        fn = sum(g == cls and p != cls for g, p in zip(gold, predicted))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        scores.append(_f1(precision, recall))
    return sum(scores) / 2


def qa_summary(group):
    """Metrics for the QA rows of one task (and optional group)."""
    # The same columns for every task (NaN where a metric doesn't apply), so the
    # rows line up in one table. Only NQ has F1 / Hits@1.
    result = {"samples": len(group), "accuracy": group["correct"].mean() * 100,
              "f1": float("nan"), "hits_at_1": float("nan"), "f1_fixed": float("nan"),
              "parse_ok": group["parse_ok"].mean() * 100}
    if "nq_precision" in group and group["nq_precision"].notna().all():  # NQ rows
        # Official F1: computed from the *averaged* precision and recall.
        # For NQ, "accuracy" is our extra exact-set-match score.
        result["f1"] = _f1(group["nq_precision"].mean(), group["nq_recall"].mean()) * 100
        result["hits_at_1"] = group["hits_at_1"].mean() * 100
        result["f1_fixed"] = _f1(group["nq_precision_fixed"].mean(),
                                 group["nq_recall_fixed"].mean()) * 100
    return pd.Series(result)


def fc_summary(group):
    """Metrics for the FC rows (true + false claims together) of one task."""
    return pd.Series({
        "samples": len(group),
        "accuracy": group["correct"].mean() * 100,
        "macro_f1": macro_f1(group["fc_gold"].tolist(), group["fc_pred"].tolist()) * 100,
        "parse_ok": group["parse_ok"].mean() * 100,
    })


def summarize(scored, by=()):
    """Return (qa_table, fc_table), grouped by task and optional extra columns."""
    keys = ["task_short", "task", *by]
    qa = scored[scored["format"] == "qa"]
    fc = scored[scored["format"] != "qa"]
    qa_table = qa.groupby(keys).apply(qa_summary, include_groups=False).reset_index()
    fc_table = fc.groupby(keys).apply(fc_summary, include_groups=False).reset_index()
    return qa_table.round(2), fc_table.round(2)

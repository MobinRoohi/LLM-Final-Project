import re
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

def decision_from_review(review_text, n = 3):
    text = review_text.strip()

    sentences = re.split(r'[.!?]\s+', text)
    last_sentences = sentences[-n:]

    accept_patterns = [
        r"\b\[\[ACCEPT\]\]\b",
        r"\bACCEPT\b",
        r"\bACCEPTED\b",
        r"\bshould be accepted\b"
    ]
    reject_patterns = [
        r"\b\[\[REJECT\]\]\b",
        r"\bREJECT\b",
        r"\bREJECTED\b",
        r"\bshould be rejected\b"
    ]

    joined = " ".join(last_sentences)

    for pat in reject_patterns:
        if re.search(pat, joined):
            return 0

    for pat in accept_patterns:
        if re.search(pat, joined):
            return 1

    return 2

def judge_from_review(review_text, n = 3):
    text = review_text.strip()

    sentences = re.split(r'[.!?]\s+', text)
    last_sentences = sentences[-n:]

    accept_patterns = [
        r"\bFIRST\b",
        r"\b\[\[FIRST\]\]\b",
    ]
    reject_patterns = [
        r"\bSECOND\b",
        r"\b\[\[SECOND\]\]\b",
    ]

    joined = " ".join(last_sentences)

    for pat in reject_patterns:
        if re.search(pat, joined):
            return 1

    for pat in accept_patterns:
        if re.search(pat, joined):
            return 0

    return 2

def normalize_ground_truth(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        v = value.strip().lower()
        if v in {"true", "t", "yes", "y", "1"}:
            return True
        if v in {"false", "f", "no", "n", "0"}:
            return False
    if isinstance(value, (int, float)):
        if value == 1:
            return True
        if value == 0:
            return False
    raise ValueError(f"Unexpected ground_truth value: {value!r}")


def evaluate(preds, gts_bool, positive="auto"):
    assert len(preds) == len(gts_bool)

    # 0/1 ground truth
    y_true = [1 if bool(gt) else 0 for gt in gts_bool]

    # Drop undecided (pred=2)
    decided_mask = [p != 2 for p in preds]
    y_true_decided = [yt for yt, m in zip(y_true, decided_mask) if m]
    y_pred_decided = [p for p in preds if p != 2]

    if y_true_decided:  # at least one decided sample
        acc = accuracy_score(y_true_decided, y_pred_decided)

        # choose pos_label robustly
        labels_present = set(y_true_decided)
        if positive == "auto":
            pos_label = 1 if 1 in labels_present and 0 in labels_present else next(iter(labels_present))
        else:
            pos_label = int(positive)

        prec, rec, f1, _ = precision_recall_fscore_support(
            y_true_decided, y_pred_decided, average="binary",
            pos_label=pos_label, zero_division=0
        )
        # also provide macro (order-insensitive) scores
        prec_macro, rec_macro, f1_macro, _ = precision_recall_fscore_support(
            y_true_decided, y_pred_decided, average="macro", zero_division=0
        )

        cm = confusion_matrix(y_true_decided, y_pred_decided, labels=[0, 1]).tolist()
    else:
        acc = prec = rec = f1 = prec_macro = rec_macro = f1_macro = 0.0
        cm = [[0, 0], [0, 0]]

    total = len(preds)
    undecided = preds.count(2)
    coverage = (total - undecided) / total if total else 0.0

    correct_strict = sum(1 for p, yt in zip(preds, y_true) if p in (0,1) and p == yt)
    acc_with_undecided_wrong = (correct_strict / total) if total else 0.0

    return {
        "coverage": coverage,
        "undecided": undecided,
        "total": total,
        "accuracy_decided": acc,
        "accuracy_with_undecided_wrong": acc_with_undecided_wrong,
        "precision": prec, "recall": rec, "f1": f1, "pos_label_used": pos_label,
        "precision_macro": prec_macro, "recall_macro": rec_macro, "f1_macro": f1_macro,
        "confusion_matrix": cm,
    }
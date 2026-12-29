"""How good is a model? Compares its answers with labels given by people."""
import math

CLASSES = ["negative", "neutral", "positive"]


def evaluate(pairs):
    """pairs: list of (label given by a person, label given by the model) -> dict with all the numbers.

    accuracy   share of comments where both agree
    low, high  95% range for the accuracy (Wilson interval): with few labels the true value is less certain
    precision  of the comments the model called X, how many really are X
    recall     of the comments that really are X, how many the model found
    f1         balance of precision and recall; macro_f1 is the plain average over the three classes
    confusion  confusion[person][model] = number of comments
    """
    n = len(pairs)
    confusion = {real: {guess: 0 for guess in CLASSES} for real in CLASSES}
    for real, guess in pairs:
        confusion[real][guess] += 1
    correct = sum(confusion[name][name] for name in CLASSES)

    share, z = (correct / n if n else 0.0), 1.96
    middle = (share + z * z / (2 * n)) / (1 + z * z / n) if n else 0.0
    spread = z * math.sqrt(share * (1 - share) / n + z * z / (4 * n * n)) / (1 + z * z / n) if n else 0.0

    per_class = {}
    for name in CLASSES:
        guessed = sum(confusion[real][name] for real in CLASSES)
        real = sum(confusion[name].values())
        precision = confusion[name][name] / guessed if guessed else 0.0
        recall = confusion[name][name] / real if real else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[name] = {"precision": precision, "recall": recall, "f1": f1, "comments": real}
    return {
        "n": n, "correct": correct, "accuracy": share, "low": middle - spread, "high": middle + spread,
        "macro_f1": sum(row["f1"] for row in per_class.values()) / len(CLASSES),
        "per_class": per_class, "confusion": confusion,
    }


def compare_models(db):
    """Results of both models on the comments that were labelled by hand."""
    labelled = list(db.label_set.find({"label": {"$in": CLASSES}}))
    main = [(doc["label"], doc["model"]) for doc in labelled if doc.get("model") in CLASSES]
    vader = [(doc["label"], doc["vader"]) for doc in labelled if doc.get("vader") in CLASSES]
    return evaluate(main), evaluate(vader)

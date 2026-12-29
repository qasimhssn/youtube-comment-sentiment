"""Finds the two-word phrases that are typical for positive or negative comments."""
import math


def telling_phrases(collection, match, sentiment, limit=8):
    """Two-word phrases that are typical for one sentiment -> list of rows with an example comment for each.

    Counting alone would list what everybody talks about. So every phrase gets a score that compares how
    often it appears in these comments with how often it appears in the others (log-odds ratio divided by
    its standard error); only phrases that are clearly more common here are shown.
    """
    here = collection.count_documents({**match, "sentiment": sentiment})
    others = collection.count_documents(match) - here
    rows = collection.aggregate([
        {"$match": match},
        {"$unwind": "$phrases"},
        {"$group": {
            "_id": "$phrases", "all": {"$sum": 1},
            "here": {"$sum": {"$cond": [{"$eq": ["$sentiment", sentiment]}, 1, 0]}},
        }},
        {"$match": {"here": {"$gte": 3}}},
    ])

    def score(row):
        a, b = row["here"] + 0.5, row["all"] - row["here"] + 0.5
        c, d = here - row["here"] + 0.5, others - (row["all"] - row["here"]) + 0.5
        return (math.log(a / c) - math.log(b / d)) / math.sqrt(1 / a + 1 / b + 1 / c + 1 / d)

    scored = sorted(((score(row), row) for row in rows), key=lambda pair: (-pair[0], pair[1]["_id"]))
    table = []
    for value, row in scored[:limit]:
        if value < 1.5:
            break
        example = collection.find_one(
            {**match, "sentiment": sentiment, "phrases": row["_id"]}, {"text": 1}, sort=[("like_count", -1)]
        )
        table.append({"Phrase": row["_id"], "Comments": row["here"], "Most liked example": example["text"]})
    return table

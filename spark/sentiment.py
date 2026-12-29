"""Step 4 of the pipeline: sentiment classification.

classify(texts) labels every text as positive, neutral or negative.

Two engines, chosen with the SENTIMENT_ENGINE environment variable:
  hf     a pre-trained Hugging Face model (default) - the project's main model
  vader  a small rule-based model: no download, very fast, useful as a baseline to compare against

The model is loaded once per Python process and then reused for every batch.
"""
import os

ENGINE = os.getenv("SENTIMENT_ENGINE", "hf").strip().lower()
MODEL = os.getenv("SENTIMENT_MODEL", "cardiffnlp/twitter-roberta-base-sentiment-latest").strip()

# Different models name their classes differently - map them all to our three labels.
LABELS = {
    "positive": "positive", "neutral": "neutral", "negative": "negative",
    "pos": "positive", "neu": "neutral", "neg": "negative",
    "label_0": "negative", "label_1": "neutral", "label_2": "positive",
}

_models = {}  # engine name -> loaded model


def _load(engine):
    if engine not in _models:
        if engine == "vader":
            from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
            _models[engine] = SentimentIntensityAnalyzer()
        else:
            import torch
            from transformers import pipeline
            torch.set_num_threads(int(os.getenv("TORCH_THREADS", "2")))
            _models[engine] = pipeline("text-classification", model=MODEL, tokenizer=MODEL, device=-1)  # -1 = CPU
        print(f"[sentiment] loaded engine={engine}" + ("" if engine == "vader" else f" model={MODEL}"), flush=True)
    return _models[engine]


def classify(texts, engine=ENGINE, batch_size=16):
    """texts: list of strings -> (labels, scores), both lists of the same length.

    label: "positive" / "neutral" / "negative"
    score: how confident the model is in that label, from 0 to 1
    batch_size: how many comments the Hugging Face model reads at once
    """
    texts = [text if isinstance(text, str) else "" for text in texts]
    if not texts:
        return [], []
    model = _load(engine)

    if engine == "vader":
        labels, scores = [], []
        for text in texts:
            compound = model.polarity_scores(text)["compound"]  # -1 (very negative) .. +1 (very positive)
            labels.append("positive" if compound >= 0.05 else "negative" if compound <= -0.05 else "neutral")
            scores.append(abs(compound))
        return labels, scores

    # long comments are cut at 128 tokens - enough for almost every YouTube comment
    results = model(texts, truncation=True, max_length=128, batch_size=batch_size)
    labels = [LABELS.get(result["label"].lower(), result["label"].lower()) for result in results]
    scores = [float(result["score"]) for result in results]
    return labels, scores

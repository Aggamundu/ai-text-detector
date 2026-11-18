"""AI-generated text detector: data handling, training helpers, metrics and inference."""

LABEL2ID = {"human": 0, "ai": 1}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}

"""
Aspect / topic classification: what is the customer actually calling about?

Ships as zero-shot classification against a fixed label set (Fraud, Enquiry,
Complaint, Billing, Loan, Account, Card, Other) so it works from day one with
no labeled training data. Once a few hundred calls have been reviewed and
corrected by the team, this can be swapped for a fine-tuned classifier for
better accuracy -- the function signature stays the same either way.
"""

import logging
from transformers import pipeline

from . import config

logger = logging.getLogger("aspect_classification")

_zero_shot_pipeline = None


def load_pipeline():
    global _zero_shot_pipeline
    if _zero_shot_pipeline is None:
        logger.info(f"Loading zero-shot classification model: {config.ZERO_SHOT_MODEL_NAME}")
        _zero_shot_pipeline = pipeline(
            "zero-shot-classification",
            model=config.ZERO_SHOT_MODEL_NAME,
        )
    return _zero_shot_pipeline


def classify_aspect(text: str) -> dict:
    """
    Returns {"aspect": "<top label>", "confidence": float, "all_scores": {...}}.
    """
    if not text or len(text.strip()) < 3:
        return {"aspect": "Unknown", "confidence": 0.0, "all_scores": {}}

    clf = load_pipeline()
    result = clf(text, candidate_labels=config.ASPECT_LABELS, multi_label=False)

    all_scores = {label: round(score, 3) for label, score in zip(result["labels"], result["scores"])}
    return {
        "aspect": result["labels"][0],
        "confidence": round(result["scores"][0], 3),
        "all_scores": all_scores,
    }

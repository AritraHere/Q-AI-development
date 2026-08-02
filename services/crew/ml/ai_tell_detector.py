"""AI-tell detector."""

from __future__ import annotations

from typing import Tuple

from .base import _load_or_train_classifier, _predict_with_confidence, force_retrain_classifier


def generate_synthetic_ai_tells() -> Tuple[list[str], list[str]]:
    samples = [
        ("I'd be happy to help you with that!", "ai_generated"),
        ("As an AI, I don't have personal opinions.", "ai_generated"),
        ("Certainly! Here's a comprehensive overview.", "ai_generated"),
        ("I hope this helps! Let me know if you have any further questions.", "ai_generated"),
        ("Absolutely! I'd be delighted to assist.", "ai_generated"),
        ("Of course! Feel free to ask me anything else.", "ai_generated"),
        ("Based on the information provided, I can offer the following insights.", "ai_generated"),
        ("Please don't hesitate to reach out if you need anything else.", "ai_generated"),
        ("I'm here to help you every step of the way.", "ai_generated"),
        ("Thank you for your patience and understanding.", "ai_generated"),
        ("It would be my pleasure to walk you through the options.", "ai_generated"),
        ("In summary, the key takeaways are as follows.", "ai_generated"),
        ("I completely understand your concern and am here to support you.", "ai_generated"),
        ("Let me know if there's anything else I can assist you with today.", "ai_generated"),
        ("Great question! Here's what you need to know.", "ai_generated"),
        ("I'd recommend the following best practices going forward.", "ai_generated"),
        ("Rest assured, we value your feedback immensely.", "ai_generated"),
        ("To clarify, allow me to elaborate further.", "ai_generated"),
        ("Thank you for bringing this to our attention.", "ai_generated"),
        ("I'm happy to provide additional clarification as needed.", "ai_generated"),
        ("Please find a detailed explanation below.", "ai_generated"),
        ("Your satisfaction is our top priority.", "ai_generated"),
        ("I appreciate you reaching out about this matter.", "ai_generated"),
        ("Is there anything else I can help you with today?", "ai_generated"),
        ("Certainly, I can help unpack that for you.", "ai_generated"),
        ("Hey — got it. I'll dig in and ping you back.", "human_like"),
        ("No worries. Here's the fix.", "human_like"),
        ("Yeah, that bug bit a few people. Patch is live.", "human_like"),
        ("Sorry about that. Credit's already on your account.", "human_like"),
        ("Short version: upgrade to Pro and you're set.", "human_like"),
        ("I owe you an update — shipping tonight.", "human_like"),
        ("Makes sense. Try this and tell me if it sticks.", "human_like"),
        ("Fair point. We missed that edge case.", "human_like"),
        ("On it. Expect a note by EOD.", "human_like"),
        ("Totally get the frustration. Here's what changed.", "human_like"),
        ("Quick answer: yes, Slack works out of the box.", "human_like"),
        ("Hmm, weird. Send me a screenshot?", "human_like"),
        ("You're right — that pricing page was confusing.", "human_like"),
        ("Done. Invoice voided.", "human_like"),
        ("Let's hop on a 10-min call if easier.", "human_like"),
        ("Not ideal. Rolling back now.", "human_like"),
        ("Appreciate the patience — root cause found.", "human_like"),
        ("Honest take: wait for next week's release.", "human_like"),
        ("I'll personally watch this ticket.", "human_like"),
        ("Cool — you're good to go.", "human_like"),
        ("My bad on the delay. Here's the status.", "human_like"),
        ("Skip the long docs — do these 3 steps.", "human_like"),
        ("We won't charge you for that month.", "human_like"),
        ("Straight talk: that feature isn't ready yet.", "human_like"),
        ("Ping me if it flares up again.", "human_like"),
    ]
    texts, labels = zip(*samples)
    return list(texts), list(labels)


_vectorizer, _clf = _load_or_train_classifier("ai_tell", generate_synthetic_ai_tells)


def predict_ai_tell(text: str) -> Tuple[str, float]:
    return _predict_with_confidence(text, _vectorizer, _clf)


def retrain() -> None:
    global _vectorizer, _clf
    _vectorizer, _clf = force_retrain_classifier("ai_tell", generate_synthetic_ai_tells)

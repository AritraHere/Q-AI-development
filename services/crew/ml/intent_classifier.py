"""Intent classifier."""

from __future__ import annotations

from typing import Tuple

from .base import _load_or_train_classifier, _predict_with_confidence, force_retrain_classifier


def generate_synthetic_intents() -> Tuple[list[str], list[str]]:
    samples = [
        ("How does your pricing work?", "pricing"),
        ("What are your subscription plans?", "pricing"),
        ("How much does the pro plan cost?", "pricing"),
        ("Do you offer annual discounts?", "pricing"),
        ("Is there a free trial?", "pricing"),
        ("Can I get a quote for 10 seats?", "pricing"),
        ("What payment methods do you accept?", "pricing"),
        ("I'm having trouble logging in", "support"),
        ("The app keeps crashing on my phone", "support"),
        ("How do I reset my password?", "support"),
        ("My dashboard is not loading", "support"),
        ("I need help setting up SSO", "support"),
        ("The export feature is broken", "support"),
        ("Can you walk me through onboarding?", "support"),
        ("I'd like to cancel my subscription", "cancellation"),
        ("Please close my account", "cancellation"),
        ("I want to stop billing next month", "cancellation"),
        ("How do I delete my workspace?", "cancellation"),
        ("We're switching vendors so cancel us", "cancellation"),
        ("What features does your product have?", "inquiry"),
        ("Can you tell me more about the API?", "inquiry"),
        ("Do you integrate with Slack?", "inquiry"),
        ("Who is this product for?", "inquiry"),
        ("How does the workflow automation work?", "inquiry"),
        ("Is there documentation available?", "inquiry"),
        ("Where can I find your security whitepaper?", "inquiry"),
        ("Your product is amazing, thank you!", "praise"),
        ("Love the new update, great work", "praise"),
        ("The support team was fantastic", "praise"),
        ("This saved us so much time", "praise"),
        ("Really impressed with the UX", "praise"),
        ("This is unacceptable, nothing works", "complaint"),
        ("I've been waiting three days for a reply", "complaint"),
        ("Your billing charged me twice", "complaint"),
        ("The quality has gone downhill", "complaint"),
        ("I'm very disappointed with the service", "complaint"),
        ("This bug has cost us hours of work", "complaint"),
        ("I want a refund for last month", "complaint"),
        ("Can someone escalate this issue please?", "support"),
        ("Looking for enterprise pricing options", "pricing"),
        ("Just curious how reporting works", "inquiry"),
        ("Please cancel ASAP", "cancellation"),
        ("Kudos to the engineering team", "praise"),
        ("Why is my invoice so high?", "pricing"),
        ("Need help with two-factor auth", "support"),
        ("Is multi-language supported?", "inquiry"),
        ("I hate the new UI", "complaint"),
        ("Thanks for the quick fix!", "praise"),
        ("How do I pause my subscription?", "cancellation"),
        ("What's included in the starter plan?", "pricing"),
        ("Hi there!", "greeting"),
        ("Hey what's up?", "greeting"),
        ("Hello!", "greeting"),
        ("Good morning", "greeting"),
        ("Yo", "greeting"),
        ("Hi, how are you?", "greeting"),
        ("Hey — just checking in", "greeting"),
    ]
    texts, labels = zip(*samples)
    return list(texts), list(labels)


_vectorizer, _clf = _load_or_train_classifier("intent", generate_synthetic_intents)


def predict_intent(text: str) -> Tuple[str, float]:
    return _predict_with_confidence(text, _vectorizer, _clf)


def retrain() -> None:
    global _vectorizer, _clf
    _vectorizer, _clf = force_retrain_classifier("intent", generate_synthetic_intents)

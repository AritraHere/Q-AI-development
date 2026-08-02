"""CLI to retrain all sklearn ML models."""

from __future__ import annotations

import argparse
import sys


def retrain_all(verbose: bool = True) -> None:
    from . import ai_tell_detector, emotion_classifier, escalation_classifier
    from . import formality_scorer, intent_classifier, urgency_classifier

    for name, mod in [
        ("intent", intent_classifier),
        ("urgency", urgency_classifier),
        ("emotion", emotion_classifier),
        ("escalation", escalation_classifier),
        ("formality", formality_scorer),
        ("ai_tell", ai_tell_detector),
    ]:
        if verbose:
            print(f"Retraining {name}...")
        mod.retrain()
    if verbose:
        print("Done. style_similarity uses pretrained MiniLM — no retrain needed.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Retrain Q-AI ML classifiers")
    parser.add_argument("-q", "--quiet", action="store_true")
    args = parser.parse_args(argv)
    retrain_all(verbose=not args.quiet)
    return 0


if __name__ == "__main__":
    sys.exit(main())

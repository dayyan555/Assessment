"""Compatibility wrapper for Section 2 classifier pipeline."""

from section2.classifier import *  # noqa: F401,F403
from section2 import classifier as _impl


if __name__ == "__main__":
    import sys

    example_sentences = [
        "My frend and me went to the stor yestarday.",
        "I wantd to go outside but my mom sed no.",
        "Wen I got home I playd with my dog.",
        "I like pizza and my sister likes tacos altho she use to like pizza.",
        "Becuz my mom said I had to come home.",
        "The big yellow one on the shelf.",
        "I ran fast and she ran faster.",
    ]

    if len(sys.argv) > 1:
        with open(sys.argv[1], "r") as f:
            input_sentences = [line.strip() for line in f if line.strip()]
    else:
        input_sentences = example_sentences

    print("Classifying sentences...")
    print("=" * 60)
    try:
        print(_impl.classify_sentences_json(input_sentences))
    except EnvironmentError as e:
        print(f"Error: {e}")
        print("\nTo run this pipeline, set your OPENROUTER_API_KEY environment variable:")
        print("  export OPENROUTER_API_KEY='your-api-key-here'")

# main.py
from dataset import TRAINING_DATA, TEST_DATA
from sentiment_classifier import SentimentClassifier
from optimizer import run_optimization


def main():
    # --- Task 1: Sentiment Analysis ---
    print("=" * 40)
    print("TASK 1: SENTIMENT CLASSIFIER")
    print("=" * 40)

    classifier = SentimentClassifier()
    classifier.train(TRAINING_DATA)

    print(f"Training complete. Vocabulary size: {len(classifier.vocab)} words.")

    for i, test_text in enumerate(TEST_DATA, 1):
        prediction, scores = classifier.predict(test_text)
        print(f"Test Case {i}: {prediction}")
        print(f"Scores: {scores}\n")

    # --- Task 2: Optimizer ---
    print("=" * 40)
    print("TASK 2: GRADIENT DESCENT OPTIMIZER")
    print("=" * 40)

    best_x, min_cost, iters = run_optimization()
    print(f"Optimized x: {best_x:.4f}")
    print(f"Minimum Cost: {min_cost:.4f}")
    print(f"Iterations: {iters}")


if __name__ == "__main__":
    main()
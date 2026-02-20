import csv
import math
import os
import random
from collections import Counter
from dataclasses import dataclass, field


LABELS = ("negative", "neutral", "positive")
VALID_LABELS = set(LABELS)


@dataclass
class SentimentModel:
    alpha: float = 1.0
    class_doc_counts: Counter = field(default_factory=Counter)
    token_counts: dict[str, Counter] = field(
        default_factory=lambda: {label: Counter() for label in LABELS}
    )
    total_tokens: Counter = field(default_factory=Counter)
    vocabulary: set[str] = field(default_factory=set)

    def train(self, dataset: list[dict[str, str]]) -> None:
        for row in dataset:
            label = row["sentiment"]
            if label not in VALID_LABELS:
                continue

            tokens = extract_features(row["review_text"])
            if not tokens:
                continue

            self.class_doc_counts[label] += 1
            self.token_counts[label].update(tokens)
            self.total_tokens[label] += len(tokens)
            self.vocabulary.update(tokens)

    def _class_prior(self, label: str) -> float:
        total_docs = sum(self.class_doc_counts.values())
        if total_docs == 0:
            return 1.0 / len(LABELS)

        return (self.class_doc_counts[label] + self.alpha) / (
            total_docs + self.alpha * len(LABELS)
        )

    def _token_likelihood(self, token: str, label: str) -> float:
        vocab_size = max(1, len(self.vocabulary))
        return (self.token_counts[label][token] + self.alpha) / (
            self.total_tokens[label] + self.alpha * vocab_size
        )

    def predict_proba(self, text: str) -> dict[str, float]:
        tokens = extract_features(text)
        if not tokens:
            return {"negative": 0.0, "neutral": 1.0, "positive": 0.0}

        log_scores: dict[str, float] = {}
        for label in LABELS:
            score = math.log(self._class_prior(label))
            for token in tokens:
                score += math.log(self._token_likelihood(token, label))
            log_scores[label] = score

        bayes_probs = softmax_from_log_scores(log_scores)
        lexical_probs = lexical_signal_scores(tokens)
        blended = blend_probabilities(bayes_probs, lexical_probs, model_weight=0.75)
        return normalize_probabilities(blended)

    def predict(self, text: str) -> tuple[str, dict[str, float]]:
        probs = self.predict_proba(text)
        label = max(LABELS, key=lambda current: probs[current])
        return label, {k: round(v, 3) for k, v in probs.items()}


POSITIVE_WORDS = {
    "amazing", "awesome", "best", "excellent", "fantastic", "good", "great",
    "love", "loved", "perfect", "satisfied", "super", "wonderful", "worth"
}

NEGATIVE_WORDS = {
    "awful", "bad", "broken", "disappointed", "hate", "hated", "horrible",
    "poor", "slow", "terrible", "useless", "waste", "worst", "wrong"
}

POSITIVE_EMOJIS = {
    "😀", "😄", "😁", "😊", "😍", "🥰", "🤩", "👍", "❤️", "💯", "🎉"
}

NEGATIVE_EMOJIS = {
    "😞", "😔", "😡", "😠", "😢", "😭", "👎", "💔", "😤", "🤮"
}

NEGATIONS = {
    "not", "never", "no", "none", "hardly", "barely", "n't"
}

INTENSIFIERS = {
    "very": 1.2,
    "really": 1.2,
    "extremely": 1.5,
    "super": 1.3,
    "too": 1.15,
}


def is_emoji(ch: str) -> bool:
    codepoint = ord(ch)
    return (
        0x1F300 <= codepoint <= 0x1FAFF
        or 0x2600 <= codepoint <= 0x27BF
        or 0xFE00 <= codepoint <= 0xFE0F
    )


def normalize_text(text: str) -> list[str]:
    normalized_chars: list[str] = []
    for ch in text:
        if ch.isalnum() or ch.isspace():
            normalized_chars.append(ch.lower())
        elif is_emoji(ch):
            normalized_chars.extend([" ", ch, " "])
        else:
            normalized_chars.append(" ")

    cleaned = "".join(normalized_chars)
    return [token for token in cleaned.split() if token]


def extract_features(text: str) -> list[str]:
    base_tokens = normalize_text(text)
    if not base_tokens:
        return []

    features: list[str] = []
    negate_window = 0
    active_intensity = 1.0

    for token in base_tokens:
        if token in NEGATIONS:
            negate_window = 3
            features.append("NEGATION_TOKEN")
            continue

        if token in INTENSIFIERS:
            active_intensity = max(active_intensity, INTENSIFIERS[token])
            features.append(f"INTENSIFIER_{token}")
            continue

        final_token = f"NOT_{token}" if negate_window > 0 else token
        features.append(final_token)

        if active_intensity > 1.0:
            features.append(f"INTENSE_{final_token}")
            active_intensity = 1.0

        if negate_window > 0:
            negate_window -= 1

    bigrams = [f"{features[i]}__{features[i + 1]}" for i in range(len(features) - 1)]
    return features + bigrams


def softmax_from_log_scores(log_scores: dict[str, float]) -> dict[str, float]:
    max_score = max(log_scores.values())
    exp_scores = {k: math.exp(v - max_score) for k, v in log_scores.items()}
    total = sum(exp_scores.values())
    if total == 0:
        return {label: 1.0 / len(LABELS) for label in LABELS}
    return {k: v / total for k, v in exp_scores.items()}


def lexical_signal_scores(tokens: list[str]) -> dict[str, float]:
    positive_hits = 0.0
    negative_hits = 0.0

    for token in tokens:
        token_value = token[4:] if token.startswith("NOT_") else token
        polarity = 1 if not token.startswith("NOT_") else -1
        weight = 1.0

        if token.startswith("INTENSE_"):
            weight = 1.35
            token_value = token_value.replace("INTENSE_", "")
            if token_value.startswith("NOT_"):
                polarity *= -1
                token_value = token_value[4:]

        if token_value in POSITIVE_WORDS or token_value in POSITIVE_EMOJIS:
            if polarity > 0:
                positive_hits += weight
            else:
                negative_hits += weight
        elif token_value in NEGATIVE_WORDS or token_value in NEGATIVE_EMOJIS:
            if polarity > 0:
                negative_hits += weight
            else:
                positive_hits += weight

    total_hits = positive_hits + negative_hits
    if total_hits == 0:
        return {"negative": 0.2, "neutral": 0.6, "positive": 0.2}

    pos = positive_hits / total_hits
    neg = negative_hits / total_hits
    neu = max(0.0, 1.0 - (pos + neg))
    return {"negative": neg, "neutral": neu, "positive": pos}


def blend_probabilities(
    model_probs: dict[str, float],
    lexical_probs: dict[str, float],
    model_weight: float,
) -> dict[str, float]:
    lexical_weight = 1.0 - model_weight
    return {
        label: (model_probs[label] * model_weight) + (lexical_probs[label] * lexical_weight)
        for label in LABELS
    }


def normalize_probabilities(probabilities: dict[str, float]) -> dict[str, float]:
    total = sum(max(0.0, value) for value in probabilities.values())
    if total == 0:
        return {label: 1.0 / len(LABELS) for label in LABELS}
    return {label: max(0.0, probabilities[label]) / total for label in LABELS}


def score_text(text: str, model: SentimentModel | None = None) -> tuple[str, dict[str, float]]:
    if model is None:
        model = SentimentModel()
        model.train(fallback_dataset())

    return model.predict(text)

    positive_hits = sum(
        1 for token in tokens if token in POSITIVE_WORDS or token in POSITIVE_EMOJIS
    )
    negative_hits = sum(
        1 for token in tokens if token in NEGATIVE_WORDS or token in NEGATIVE_EMOJIS
    )
    total_hits = positive_hits + negative_hits

    if total_hits == 0:
        return "neutral", {"negative": 0.1, "neutral": 0.8, "positive": 0.1}

    positive_score = positive_hits / total_hits
    negative_score = negative_hits / total_hits
    neutral_score = max(0.0, 1.0 - (positive_score + negative_score))

    if positive_score > negative_score:
        label = "positive"
    elif negative_score > positive_score:
        label = "negative"
    else:
        label = "neutral"

    return label, {
        "negative": round(negative_score, 3),
        "neutral": round(neutral_score, 3),
        "positive": round(positive_score, 3),
    }


def load_reviews_from_csv(csv_path: str) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    with open(csv_path, "r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        for row in reader:
            review = (row.get("review_text") or "").strip()
            if review:
                sentiment = (row.get("sentiment") or "").strip().lower()
                if sentiment in VALID_LABELS:
                    rows.append({"review_text": review, "sentiment": sentiment})
    return rows


def fallback_dataset() -> list[dict[str, str]]:
    return [
        {"review_text": "This product is amazing 😍 and worth every rupee.", "sentiment": "positive"},
        {"review_text": "The quality is terrible 😞 and delivery was slow.", "sentiment": "negative"},
        {"review_text": "Item is okay, nothing special.", "sentiment": "neutral"},
        {"review_text": "Excellent build and fantastic customer support.", "sentiment": "positive"},
        {"review_text": "Broken on arrival 👎 worst purchase.", "sentiment": "negative"},
    ]


def print_dataset_preview(dataset: list[dict[str, str]]) -> None:
    print("\n--- First 5 rows of the data ---")
    for index, row in enumerate(dataset[:5], start=1):
        print(f"{index}. sentiment={row['sentiment']:<8} review_text={row['review_text']}")


def evaluate_on_dataset(dataset: list[dict[str, str]]) -> None:
    rng = random.Random(42)
    shuffled = dataset[:]
    rng.shuffle(shuffled)

    if len(shuffled) >= 6:
        split_index = max(1, int(len(shuffled) * 0.8))
        train_set = shuffled[:split_index]
        eval_set = shuffled[split_index:]
        print(f"\nUsing train/test split: {len(train_set)} train / {len(eval_set)} test")
    else:
        train_set = shuffled
        eval_set = shuffled
        print("\nDataset too small for split; evaluating on training data.")

    model = SentimentModel()
    model.train(train_set)

    true_labels: list[str] = []
    predicted_labels: list[str] = []

    for item in eval_set:
        predicted, _ = score_text(item["review_text"], model=model)
        true_labels.append(item["sentiment"])
        predicted_labels.append(predicted)

    correct = sum(1 for expected, predicted in zip(true_labels, predicted_labels) if expected == predicted)
    accuracy = (correct / len(eval_set)) * 100 if eval_set else 0.0

    print("\nModel performance on data:")
    print(f"Accuracy: {accuracy:.2f}% ({correct}/{len(eval_set)})")
    print("Prediction breakdown:")
    counts = Counter(predicted_labels)
    for label in ["negative", "neutral", "positive"]:
        print(f"  - {label}: {counts.get(label, 0)}")

    print("\nConfusion matrix (rows=true, cols=pred):")
    matrix = {label: Counter() for label in LABELS}
    for expected, predicted in zip(true_labels, predicted_labels):
        matrix[expected][predicted] += 1

    print("            negative  neutral  positive")
    for row_label in LABELS:
        print(
            f"{row_label:<10}"
            f"{matrix[row_label]['negative']:>9}"
            f"{matrix[row_label]['neutral']:>9}"
            f"{matrix[row_label]['positive']:>10}"
        )


def predict_new_review(model: SentimentModel) -> None:
    new_review_text = "The product is great 😍, but the shipping was slow 😞. It's just okay."
    predicted_sentiment, confidence = score_text(new_review_text, model=model)

    print("\n--- Predicting Sentiment for a New Review ---")
    print(f"New Review: '{new_review_text}'")
    print(f"Predicted Sentiment: {predicted_sentiment}")
    print("\nConfidence for each sentiment:")
    for sentiment in ["negative", "neutral", "positive"]:
        print(f"  - {sentiment}: {confidence[sentiment] * 100:.1f}%")


def main() -> None:
    script_dir = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(script_dir, "data.csv")

    if os.path.exists(csv_path):
        dataset = load_reviews_from_csv(csv_path)
        if dataset:
            print(f"Dataset loaded successfully from: {csv_path}")
        else:
            print(f"Found {csv_path}, but no valid review rows. Using built-in sample dataset.")
            dataset = fallback_dataset()
    else:
        print(f"No data.csv found at {csv_path}. Using built-in sample dataset.")
        dataset = fallback_dataset()

    print_dataset_preview(dataset)
    evaluate_on_dataset(dataset)

    model = SentimentModel()
    model.train(dataset)
    predict_new_review(model)


if __name__ == "__main__":
    main()
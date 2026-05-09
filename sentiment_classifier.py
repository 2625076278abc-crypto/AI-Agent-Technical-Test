# sentiment_classifier.py

class SentimentClassifier:
    def __init__(self):
        self.word_counts = {"Happy": {}, "Frustrated": {}}
        self.class_counts = {"Happy": 0, "Frustrated": 0}
        self.vocab = set()

    def tokenize(self, text):
        clean_text = "".join([c.lower() for c in text if c.isalnum() or c.isspace()])
        return clean_text.split()

    def train(self, data):
        for item in data:
            label = item["label"]
            self.class_counts[label] += 1
            words = self.tokenize(item["text"])
            for word in words:
                self.word_counts[label][word] = self.word_counts[label].get(word, 0) + 1
                self.vocab.add(word)

    def predict(self, text):
        words = self.tokenize(text)
        scores = {}
        total_samples = sum(self.class_counts.values())
        vocab_size = len(self.vocab)

        for label in ["Happy", "Frustrated"]:
            score = self.class_counts[label] / total_samples
            total_words_in_class = sum(self.word_counts[label].values())

            for word in words:
                # Laplace Smoothing [cite: 17]
                word_occurence = self.word_counts[label].get(word, 0) + 1
                score *= (word_occurence / (total_words_in_class + vocab_size))
            scores[label] = score

        return max(scores, key=scores.get), scores
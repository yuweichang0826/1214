import math
import random


class SimpleMLP:
    def __init__(self, input_size, hidden_size, seed=42):
        random.seed(seed)
        self.w1 = [
            [random.uniform(-1, 1) for _ in range(hidden_size)]
            for _ in range(input_size)
        ]
        self.b1 = [0.0] * hidden_size
        self.w2 = [random.uniform(-1, 1) for _ in range(hidden_size)]
        self.b2 = 0.0

    @staticmethod
    def sigmoid(value):
        return 1.0 / (1.0 + math.exp(-value))

    def predict(self, x):
        hidden = [
            self.sigmoid(
                sum(x[i] * self.w1[i][j] for i in range(len(x))) + self.b1[j]
            )
            for j in range(len(self.w2))
        ]
        output = self.sigmoid(sum(hidden[j] * self.w2[j] for j in range(len(hidden))) + self.b2)
        return output, hidden

    def train(self, samples, labels, epochs=10000, learning_rate=0.5):
        for epoch in range(epochs):
            total_loss = 0.0

            for x, expected in zip(samples, labels):
                output, hidden = self.predict(x)
                error = output - expected
                total_loss += error * error

                output_delta = error * output * (1.0 - output)
                hidden_delta = [
                    hidden[j] * (1.0 - hidden[j]) * output_delta * self.w2[j]
                    for j in range(len(hidden))
                ]

                for j in range(len(hidden)):
                    self.w2[j] -= learning_rate * output_delta * hidden[j]
                self.b2 -= learning_rate * output_delta

                for i in range(len(x)):
                    for j in range(len(hidden)):
                        self.w1[i][j] -= learning_rate * hidden_delta[j] * x[i]
                for j in range(len(hidden)):
                    self.b1[j] -= learning_rate * hidden_delta[j]

            if (epoch + 1) % 2000 == 0:
                print(f"epoch={epoch + 1}, loss={total_loss / len(samples):.6f}")


if __name__ == "__main__":
    samples = [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]
    labels = [0.0, 1.0, 1.0, 0.0]

    model = SimpleMLP(input_size=2, hidden_size=4)
    model.train(samples, labels)

    print("\nPredictions:")
    for x in samples:
        probability, _ = model.predict(x)
        print(f"{x} -> {probability:.4f}")


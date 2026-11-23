import math
import random


class EmbeddingTable:
    """Store and learn a numerical vector for each token ID."""

    def __init__(self, vocabulary_size, embedding_dim, seed=0):
        if (
            not isinstance(vocabulary_size, int)
            or isinstance(vocabulary_size, bool)
            or vocabulary_size <= 0
        ):
            raise ValueError("Vocabulary size must be a positive integer.")

        if (
            not isinstance(embedding_dim, int)
            or isinstance(embedding_dim, bool)
            or embedding_dim <= 0
        ):
            raise ValueError("Embedding dimension must be a positive integer.")

        if not isinstance(seed, int) or isinstance(seed, bool):
            raise TypeError("Seed must be an integer.")

        self.vocabulary_size = vocabulary_size
        self.embedding_dim = embedding_dim

        random_generator = random.Random(seed)
        limit = math.sqrt(3.0 / embedding_dim)

        self.vectors = [
            [
                random_generator.uniform(-limit, limit)
                for _ in range(embedding_dim)
            ]
            for _ in range(vocabulary_size)
        ]

        self.gradients = [
            [0.0] * embedding_dim
            for _ in range(vocabulary_size)
        ]

    def validate_token_id(self, token_id):
        if not isinstance(token_id, int) or isinstance(token_id, bool):
            raise TypeError("Token ID must be an integer.")

        if not 0 <= token_id < self.vocabulary_size:
            raise ValueError(f"Invalid token ID: {token_id}")

    def forward(self, token_id):
        """Return a copy of the vector belonging to a token."""
        self.validate_token_id(token_id)
        return list(self.vectors[token_id])

    def backward(self, token_id, output_gradient):
        """Accumulate gradients for the selected token vector."""

        self.validate_token_id(token_id)

        if len(output_gradient) != self.embedding_dim:
            raise ValueError("Gradient length does not match embedding size.")

        for index, value in enumerate(output_gradient):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError("Gradient values must be numbers.")

            if not math.isfinite(value):
                raise ValueError("Gradient values must be finite.")

            self.gradients[token_id][index] += value

    def zero_gradients(self):
        """Reset accumulated gradients before a new training batch."""
        self.gradients = [
            [0.0] * self.embedding_dim
            for _ in range(self.vocabulary_size)
        ]

    def update(self, learning_rate):
        """Update embedding vectors using accumulated gradients."""

        if (
            isinstance(learning_rate, bool)
            or not isinstance(learning_rate, (int, float))
            or not math.isfinite(learning_rate)
            or learning_rate <= 0
        ):
            raise ValueError("Learning rate must be a positive finite number.")

        for token_id in range(self.vocabulary_size):
            for index in range(self.embedding_dim):
                self.vectors[token_id][index] -= (
                    learning_rate * self.gradients[token_id][index]
                )

    def parameters_are_finite(self):
        return all(
            math.isfinite(value)
            for vector in self.vectors
            for value in vector
        )

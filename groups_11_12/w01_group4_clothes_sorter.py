"""Group 4 (w01) - Clothing classification and error analysis."""

import numpy as np
import pandas as pd

from ml_base import FASHION_LABELS, ImageAnalysis


class ClothesSorter(ImageAnalysis):
    """Evaluate clothing classification accuracy and mistakes.

    Usage:
        model = ClothesSorter(images, labels, network).fit()
        model.per_kind()
        model.confusion()
    """

    def __init__(self, images, labels, network):
        """Initialize images, labels and a validated network."""
        super().__init__(images, labels)
        self.network = self.check_network(network)

    def fit(self):
        """Calculate predictions, accuracy and baseline.
        Store results and return self.
        """
        self.predictions_ = self.network.predict(self.images)

        accuracy = float(
            (self.predictions_ == self.labels).mean()
        )

        counts = np.bincount(self.labels, minlength=10)
        baseline = counts.max() / len(self.labels)

        self.results_ = {
            "accuracy": round(accuracy, 3),
            "baseline_accuracy": round(float(baseline), 3),
            "n_photos": len(self.images)
        }

        return self

    def per_kind(self):
        """Return accuracy per clothing category, worst first.

        Raises RuntimeError if fit() was not called.
        """
        self.check_fitted()

        names = np.array(FASHION_LABELS)[self.labels]
        correct = self.predictions_ == self.labels

        return (
            pd.Series(correct)
            .groupby(names)
            .mean()
            .reindex(FASHION_LABELS)
            .round(3)
            .sort_values()
        )

    def confusion(self):
        """Return a 10 by 10 confusion matrix.

        Rows represent actual categories.
        Columns represent predicted categories.
        """
        self.check_fitted()

        real_names = np.array(FASHION_LABELS)[self.labels]
        read_names = np.array(FASHION_LABELS)[self.predictions_]

        matrix = pd.crosstab(
            real_names,
            read_names,
            rownames=["real"],
            colnames=["read"]
        )

        return matrix.reindex(
            index=FASHION_LABELS,
            columns=FASHION_LABELS,
            fill_value=0
        )

    def most_confused(self, k=3):
        """Return the k most frequent classification mistakes.

        Raises ValueError if k is not a positive integer.
        Raises RuntimeError if fit() was not called.
        """
        self.check_fitted()

        if (
            isinstance(k, (bool, np.bool_))
            or not isinstance(k, (int, np.integer))
            or k < 1
        ):
            raise ValueError("k must be a positive integer")

        matrix = self.confusion()

        mistakes = matrix.stack().reset_index()
        mistakes.columns = ["real", "read", "photos"]

        mistakes = mistakes[
            (mistakes["real"] != mistakes["read"])
            & (mistakes["photos"] > 0)
        ]

        return (
            mistakes.sort_values("photos", ascending=False)
            .head(k)
            .reset_index(drop=True)
        )

    def read(self, image):
        """Return the predicted clothing name and probability.

        Raises ValueError for incorrect image shape.
        Raises RuntimeError if fit() was not called.
        """
        self.check_fitted()

        image = np.asarray(image)

        if image.shape != (28, 28):
            raise ValueError("Image must have shape (28, 28)")

        probabilities = self.network.predict_proba(image)[0]
        label = int(probabilities.argmax())

        return (
            FASHION_LABELS[label],
            round(float(probabilities[label]), 3)
        )

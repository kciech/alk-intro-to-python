"""Group 5 (w03) - Route uncertain clothing photos to a person.

Authors: Yevhenii, Filip, Wiktor
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from ml_base import FASHION_LABELS, ImageAnalysis, show_image      # NO keras here - the website has none


class ConfidenceGate(ImageAnalysis):
    """Compare confidence thresholds on labelled 28 by 28 photos.

    Usage:
        model = ConfidenceGate(X_test, y_test, network).fit()
        model.workload(0.9)
    """

    def __init__(self, images, labels, network, thresholds=(0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99)):
        """Use a loaded CNN and thresholds strictly between zero and one."""
        super().__init__(images, labels)               # FIRST: the checks of ImageAnalysis + self.images, self.labels, self.results_
        self.network = self.check_network(network)     # TypeError if it is not a loaded network
        self.thresholds = sorted(set(thresholds))
        if not self.thresholds or any(not 0 < t < 1 for t in self.thresholds):
            raise ValueError("Choose thresholds between 0 and 1, excluding both ends.")
        if not len(images) or images.shape[1:] != (28, 28):
            raise ValueError("Provide at least one 28 by 28 photo.")

    def fit(self):
        """Store confidence, correctness and the threshold table. Empty groups have NaN accuracy. Return self."""
        probabilities = self.network.predict_proba(self.images)
        self.confidence_ = probabilities.max(axis=1)
        self.correct_ = probabilities.argmax(axis=1) == self.labels
        rows = []
        for t in self.thresholds:
            auto = self.confidence_ >= t
            accuracy = self.correct_[auto].mean() if auto.any() else np.nan
            rest = self.correct_[~auto].mean() if (~auto).any() else np.nan
            rows.append([t, auto.mean(), accuracy, rest])
        table = pd.DataFrame(rows, columns=["threshold", "automatic", "accuracy_automatic", "accuracy_rest"])
        self.results_ = table.set_index("threshold").round(3)
        return self

    def decide(self, image, threshold):
        """Return the predicted kind, probability and route for one photo after fit()."""
        self.check_fitted()
        if not 0 < threshold < 1:
            raise ValueError("Use a threshold strictly between 0 and 1.")
        if np.shape(image) != (28, 28):
            raise ValueError("Choose one 28 by 28 photo.")
        p = self.network.predict_proba(image)[0]
        probability = float(p.max())
        return {"kind": FASHION_LABELS[p.argmax()], "probability": probability,
                "decision": "automatic" if probability >= threshold else "person"}

    def threshold_for(self, target=0.97):
        """Return the lowest tested threshold meeting the target after fit(), or None."""
        self.check_fitted()
        if not 0 < target <= 1:
            raise ValueError("The target must be above 0 and at most 1.")
        for t in self.thresholds:
            auto = self.confidence_ >= t
            if auto.any() and self.correct_[auto].mean() >= target:
                return t
        return None

    def workload(self, threshold, photos_per_day=1000):
        """Estimate daily automatic decisions, manual checks and automatic errors after fit()."""
        self.check_fitted()
        if not 0 < threshold < 1:
            raise ValueError("Use a threshold strictly between 0 and 1.")
        if not isinstance(photos_per_day, (int, np.integer)) or photos_per_day < 0:
            raise ValueError("Use a non-negative whole number of photos.")
        auto = self.confidence_ >= threshold
        automatic = round(photos_per_day * auto.mean())
        mistakes = round(photos_per_day * (auto & ~self.correct_).mean())
        return {"automatic": automatic, "to_person": int(photos_per_day) - automatic,
                "expected_mistakes": mistakes}

    def plot(self):
        """Plot automatic share and accuracy after fit() and return the Axes."""
        self.check_fitted()
        fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
        ax.plot(self.results_.index, 100 * self.results_.automatic, "o-", label="Share labelled automatically")
        ax.plot(self.results_.index, 100 * self.results_.accuracy_automatic, "s--", label="Accuracy on automatic labels")
        ax.set(xlabel="Minimum confidence (0 to 1)", ylabel="Percent (%)", ylim=(0, 105))
        ax.legend(loc="lower left")
        return ax

    def referrals(self, threshold):
        """Count photos sent to a person by true kind after fit(), highest count first."""
        self.check_fitted()
        if not 0 < threshold < 1:
            raise ValueError("Use a threshold strictly between 0 and 1.")
        labels = self.labels[self.confidence_ < threshold]
        counts = np.bincount(labels, minlength=10)
        return pd.Series(counts, index=FASHION_LABELS).sort_values(ascending=False)

    def calibration(self):
        """Return count, mean confidence and observed accuracy from 87.5% up to 92.5% after fit()."""
        self.check_fitted()
        near = (self.confidence_ >= 0.875) & (self.confidence_ < 0.925)
        if not near.any():
            return 0, np.nan, np.nan
        return int(near.sum()), self.confidence_[near].mean(), self.correct_[near].mean()

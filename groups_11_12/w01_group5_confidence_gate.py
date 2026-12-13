"""Group 5 (w01) - confidence_gate: let the network decide alone only when it is sure - the other photos go to a person.

Authors: Maksym, Mateusz, Paulina
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from ml_base import FASHION_LABELS, ImageAnalysis      # NO keras here - the website has none

DEFAULT_THRESHOLDS = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99)
TOLERANCE = 1e-5          # float32 rounding: far smaller than any threshold step a person would choose


def _check_share(value, name, low_open=True, high_open=True):
    """Return `value` as a float if it is a number inside (0, 1); TypeError / ValueError otherwise."""
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise TypeError(f"{name} must be a number between 0 and 1, got {value!r}")
    value = float(value)
    too_low = value <= 0 if low_open else value < 0
    too_high = value >= 1 if high_open else value > 1
    if np.isnan(value) or too_low or too_high:
        raise ValueError(f"{name} must be between 0 and 1, got {value}")
    return value


class ConfidenceGate(ImageAnalysis):
    """Decides which photos the network may sort alone (it is sure enough) and which go to a person.

    The network's highest probability for a photo = its confidence. A photo with confidence >= threshold is sorted
    automatically; every other photo is checked by a person.

    Usage:
        gate = ConfidenceGate(X_test, y_test, network).fit()
        gate.results_                      # one row per threshold: automatic share, accuracy of both groups
        gate.threshold_for(0.97)           # the smallest threshold whose automatic decisions are >= 97% right
        gate.workload(0.9)                 # photos per day: automatic, to a person, expected mistakes
        gate.decide(X_test[0], 0.9)        # one photo: kind, probability, "automatic" / "person"
        gate.plot()
    """

    def __init__(self, images, labels, network, thresholds=DEFAULT_THRESHOLDS):
        """Store the photos, the labels, the network and the thresholds of the table.

        Args:
            images: NumPy array (n, 28, 28), pixels 0-255 - e.g. X_test.
            labels: the real kinds, one int 0-9 per photo.
            network: a network from load_network(...).
            thresholds: the thresholds for the table in results_, every one strictly between 0 and 1.

        Raises:
            TypeError: images is not a NumPy array, network is not a loaded network, a threshold is not a number.
            ValueError: wrong shape, labels do not match the photos, no thresholds, a threshold outside (0, 1).
        """
        super().__init__(images, labels)
        self.network = self.check_network(network)
        thresholds = list(thresholds)
        if len(thresholds) == 0:
            raise ValueError("thresholds must contain at least one threshold")
        self.thresholds = sorted({_check_share(t, "every threshold") for t in thresholds})
        self.probabilities_ = None

    def fit(self):
        """Read every photo once: confidence_ (highest probability), predictions_ and correct_ (True / False).

        results_ = DataFrame, index `threshold`, columns `automatic` (share of photos with confidence >= threshold),
        `accuracy_automatic` (accuracy on those photos) and `accuracy_rest` (how the network would have done on the
        photos that go to a person) - 3 decimals; NaN when a group is empty.

        Returns:
            self
        """
        self.probabilities_ = self.network.predict_proba(self.images)          # (n, 10)
        self.confidence_ = self.probabilities_.max(axis=1)
        self.predictions_ = self.probabilities_.argmax(axis=1)
        self.correct_ = self.predictions_ == self.labels
        rows = []
        for threshold in self.thresholds:
            sure = self.confidence_ >= threshold
            rows.append({
                "threshold": threshold,
                "automatic": sure.mean(),
                "accuracy_automatic": self.correct_[sure].mean() if sure.any() else np.nan,
                "accuracy_rest": self.correct_[~sure].mean() if (~sure).any() else np.nan,
            })
        self.results_ = pd.DataFrame(rows).set_index("threshold").round(3)
        return self

    def decide(self, image, threshold):
        """The decision for ONE photo.

        Args:
            image: NumPy array of shape (28, 28).
            threshold: a number strictly between 0 and 1.

        Returns:
            dict {"kind": name read, "probability": its probability (3 decimals),
                  "decision": "automatic" if probability >= threshold else "person"}

        Raises:
            RuntimeError: fit() was not called.
            TypeError / ValueError: a bad threshold or an image that is not (28, 28).
        """
        self.check_fitted()
        threshold = _check_share(threshold, "threshold")
        if not isinstance(image, np.ndarray) or image.shape != (28, 28):
            raise ValueError(f"image must be ONE photo: a NumPy array of shape (28, 28), "
                             f"got {getattr(image, 'shape', type(image).__name__)}")
        probabilities = self.network.predict_proba(image)[0]
        best = int(probabilities.argmax())
        probability = float(probabilities[best])
        # One photo alone and the same photo inside the batch of fit() can differ in the 7th decimal (float32).
        # Without this tolerance a photo exactly AT the threshold was sent to a person (our test caught it).
        automatic = probability >= threshold - TOLERANCE
        return {"kind": FASHION_LABELS[best], "probability": round(probability, 3),
                "decision": "automatic" if automatic else "person"}

    def threshold_for(self, target=0.97):
        """The smallest threshold of the table whose automatic decisions are at least `target` right, or None.

        Raises:
            RuntimeError: fit() was not called.
            TypeError / ValueError: target is not a number in (0, 1].
        """
        self.check_fitted()
        target = _check_share(target, "target", high_open=False)
        good = self.results_.index[self.results_["accuracy_automatic"] >= target]
        return float(good[0]) if len(good) else None

    def workload(self, threshold, photos_per_day=1000):
        """Whole photos per day for ANY threshold (not only the thresholds of the table).

        Returns:
            dict {"automatic": photos sorted by the network, "to_person": photos a person checks,
                  "expected_mistakes": wrong automatic decisions that slip through}

        Raises:
            RuntimeError: fit() was not called.
            TypeError / ValueError: a bad threshold, photos_per_day not a whole number >= 1.
        """
        self.check_fitted()
        threshold = _check_share(threshold, "threshold")
        if isinstance(photos_per_day, bool) or not isinstance(photos_per_day, (int, np.integer)):
            raise TypeError(f"photos_per_day must be a whole number, got {photos_per_day!r}")
        if photos_per_day < 1:
            raise ValueError(f"photos_per_day must be at least 1, got {photos_per_day}")
        sure = self.confidence_ >= threshold
        automatic = round(photos_per_day * sure.mean())
        return {"automatic": int(automatic),
                "to_person": int(photos_per_day - automatic),
                "expected_mistakes": int(round(photos_per_day * (sure & ~self.correct_).mean()))}

    def to_person_by_kind(self, threshold):
        """Series, index = the 10 kind names: the share of photos of each REAL kind sent to a person, biggest first."""
        self.check_fitted()
        threshold = _check_share(threshold, "threshold")
        names = np.array(FASHION_LABELS)[self.labels]
        unsure = pd.Series(self.confidence_ < threshold).groupby(names).mean()
        return unsure.reindex(FASHION_LABELS).round(3).sort_values(ascending=False).rename("to_person")

    def calibration(self, edges=(0.0, 0.5, 0.7, 0.9, 0.99, 1.0)):
        """Is "90% sure" really right 90% of the time? DataFrame: one row per confidence band,
        columns `photos`, `mean_confidence`, `accuracy` (3 decimals)."""
        self.check_fitted()
        bands = pd.cut(self.confidence_, bins=list(edges), include_lowest=True)
        table = pd.DataFrame({"band": bands, "confidence": self.confidence_, "correct": self.correct_})
        grouped = table.groupby("band", observed=True)
        result = pd.DataFrame({"photos": grouped.size(),
                               "mean_confidence": grouped["confidence"].mean(),
                               "accuracy": grouped["correct"].mean()})
        result.index = result.index.astype(str)
        return result.round(3)

    def plot(self, ax=None):
        """`automatic` and `accuracy_automatic` over the threshold. Returns the Axes."""
        self.check_fitted()
        if ax is None:
            _, ax = plt.subplots(figsize=(6, 3.5))
        ax.plot(self.results_.index, self.results_["automatic"], "o-", label="share decided automatically")
        ax.plot(self.results_.index, self.results_["accuracy_automatic"], "s-", label="accuracy of automatic decisions")
        ax.set(xlabel="threshold (the network's highest probability)", ylabel="share",
               title="Higher threshold: fewer automatic decisions, but more of them right", ylim=(0, 1.02))
        ax.grid(alpha=0.3)
        ax.legend(loc="lower left")
        return ax

"""Group 1 (w01), Card 1. Recognise handwritten digits with a neural network.

Authors: Maksym, Szymon, Maciej.
"""

from numbers import Integral, Real

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

from ml_base import Analysis, PIXELS


class DigitReader(Analysis):
    """Train a neural network to recognise one digit in an 8 × 8 image.

    The input table has one row per image, one column per pixel (p0 to p63),
    and a `digit` label from 0 to 9. Pixel intensities range from 0 to 16.
    Call fit() before using predict(), probabilities(), or confusion().
    """

    required_columns = ["digit"]

    def __init__(self, digits, hidden=(64,), alpha=0.0001):
        """Copy the digit table and store the network settings.

        Raise ValueError if hidden is not a nonempty tuple of positive
        integers or alpha is not a finite, non-negative number.
        """
        super().__init__(digits)
        if not isinstance(hidden, tuple) or not hidden or any(
            isinstance(size, bool) or not isinstance(size, Integral) or size <= 0
            for size in hidden
        ):
            raise ValueError("hidden must be a nonempty tuple of positive integers")
        if isinstance(alpha, bool) or not isinstance(alpha, Real) or not np.isfinite(alpha) or alpha < 0:
            raise ValueError("alpha must be a finite, non-negative number")
        self.hidden = hidden
        self.alpha = float(alpha)

    def fit(self):
        """Fit on 75% of the images and evaluate on a stratified holdout.

        Store unscaled held-out pixels and labels in X_test_ and y_test_.
        Store model and baseline accuracy and the split sizes in results_.
        Return self. Invalid training data raises ValueError.
        """
        missing = [column for column in PIXELS if column not in self.data.columns]
        if missing:
            raise ValueError(f"missing pixel columns: {', '.join(missing)}")
        try:
            pixels = self.data.loc[:, PIXELS].astype(float)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("the pixel columns must contain numbers from 0 to 16") from exc
        intensities = pixels.to_numpy()
        if not np.isfinite(intensities).all() or ((intensities < 0) | (intensities > 16)).any():
            raise ValueError("pixel values must be finite and between 0 and 16")

        labels = self.data["digit"]
        if not labels.isin(range(10)).all() or labels.nunique() < 2:
            raise ValueError("digit labels must include at least two classes from 0 to 9")
        X_train, X_test, y_train, y_test = train_test_split(
            pixels, labels.astype(int), test_size=0.25, random_state=0, stratify=labels
        )
        model = MLPClassifier(
            hidden_layer_sizes=self.hidden, alpha=self.alpha, max_iter=500, random_state=0
        ).fit(X_train / 16, y_train)
        baseline = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
        predictions = model.predict(X_test / 16)
        counts = confusion_matrix(y_test, predictions, labels=list(range(10)))

        self.model_ = model
        self.X_test_, self.y_test_ = X_test, y_test
        self._confusion = pd.DataFrame(
            counts,
            index=[f"real {digit}" for digit in range(10)],
            columns=[f"read {digit}" for digit in range(10)],
        )
        self.results_ = {
            "accuracy": float((predictions == y_test).mean()),
            "baseline_accuracy": float(baseline.score(X_test, y_test)),
            "n_train": len(X_train),
            "n_test": len(X_test),
        }
        return self

    def _image_row(self, image):
        """Validate one image and give it the same scale and columns as training."""
        try:
            raw_pixels = np.asarray(image)
            if np.iscomplexobj(raw_pixels):
                raise ValueError("complex pixel intensities are invalid")
            pixels = raw_pixels.astype(float)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("image pixels must be numeric") from exc
        if pixels.shape not in ((64,), (8, 8)):
            raise ValueError("image must be an 8 × 8 array or a flat sequence of 64 pixels")
        if not np.isfinite(pixels).all() or ((pixels < 0) | (pixels > 16)).any():
            raise ValueError("image pixels must be finite and between 0 and 16")
        return pd.DataFrame(pixels.reshape(1, 64) / 16, columns=PIXELS)

    def predict(self, image):
        """Return the predicted digit as an int for one 8 × 8 image or 64 pixels.

        Raise RuntimeError before fit() and ValueError for an invalid image.
        """
        self.check_fitted()
        return int(self.model_.predict(self._image_row(image))[0])

    def probabilities(self, image):
        """Return a Series of probabilities for digits 0–9, rounded to 3 decimals.

        Raise RuntimeError before fit() and ValueError for an invalid image.
        """
        self.check_fitted()
        values = self.model_.predict_proba(self._image_row(image))[0]
        return pd.Series(values, index=self.model_.classes_).reindex(range(10), fill_value=0).round(3)

    def confusion(self):
        """Return a copy of the held-out confusion matrix with actual digits in rows.

        The ordered columns contain predicted digits. Raise RuntimeError before fit().
        """
        self.check_fitted()
        return self._confusion.copy()

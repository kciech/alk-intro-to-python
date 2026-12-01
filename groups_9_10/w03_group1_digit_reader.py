"""Group 1 (w03) - digit_reader: a neural network that reads handwritten digits (8 x 8 pixels).

Authors: Natalia, Agata, Darya, Christina
"""
import numpy as np                                                   # numbers and arrays
import pandas as pd                                                  # tables (DataFrame, Series)
from sklearn.dummy import DummyClassifier                            # the baseline: always the most frequent digit
from sklearn.metrics import confusion_matrix                         # counts real digit vs read digit
from sklearn.model_selection import train_test_split                 # splits the data into train and test
from sklearn.neural_network import MLPClassifier                     # the neural network

from ml_base import Analysis, PIXELS                                 # the parent class + the 64 pixel column names


class DigitReader(Analysis):
    """A neural network that reads ONE handwritten digit (0-9) from an 8 x 8 image.

    Usage:
        reader = DigitReader(digits, hidden=(64,)).fit()
        reader.results_["accuracy"]          # accuracy on the test images
        reader.predict(image)                # the digit in one image
        reader.probabilities(image)          # how sure the network is about each digit
        reader.confusion()                   # which digits get confused
    """
    required_columns = ["digit"]                                     # Analysis checks that this column exists

    def __init__(self, digits, hidden=(64,), alpha=0.0001):
        """digits: the table from load_digits_table().
        hidden: the hidden layers as a tuple of positive ints, e.g. (64,) or (32, 16).
        alpha: how strongly the network is kept simple (regularisation).

        Raises:
            TypeError: if digits is not a DataFrame (from Analysis)
            ValueError: if the column "digit" is missing, or hidden is not a tuple of positive ints
        """
        super().__init__(digits)                                     # FIRST: the checks of Analysis + self.data
        if not isinstance(hidden, tuple) or len(hidden) == 0:        # must be a tuple with at least one layer
            raise ValueError("hidden must be a tuple like (64,) or (32, 16)")
        for size in hidden:                                          # check every layer
            if not isinstance(size, int) or size < 1:                # each layer = a whole number >= 1
                raise ValueError("every layer in hidden must be a positive int")
        self.hidden = hidden                                         # remember the settings
        self.alpha = alpha

    def fit(self):
        """Split 75/25, train the network on the training images (pixels / 16) and test it.

        Stores in self.results_ a dict {"accuracy", "baseline_accuracy", "n_train", "n_test"}
        (both accuracies on the TEST images). Returns self.
        """
        X = self.data[PIXELS].to_numpy()                             # 64 pixel values per image (0-16)
        y = self.data["digit"].to_numpy()                            # the right answer for each image
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.25, random_state=0, stratify=y)        # 25% for the test, same share of every digit
        self.X_test_ = X_test                                        # keep the test images (still 0-16)
        self.y_test_ = y_test                                        # ... and their right answers
        self.net_ = MLPClassifier(hidden_layer_sizes=self.hidden, alpha=self.alpha,
                                  max_iter=500, random_state=0)      # create the network
        self.net_.fit(X_train / 16, y_train)                         # train it on pixels 0-1 (/16)
        baseline = DummyClassifier().fit(X_train, y_train)           # the "dumb" model for comparison
        self.results_ = {
            "accuracy": self.net_.score(X_test / 16, y_test),        # share of test images read right
            "baseline_accuracy": baseline.score(X_test, y_test),     # the same for the baseline
            "n_train": len(X_train),                                 # how many images we learned from
            "n_test": len(X_test),                                   # how many images we tested on
        }
        return self                                                  # so we can write DigitReader(...).fit()

    def _prepare(self, image):
        """Turn ONE image into a one-row table of 64 values 0-1, exactly like in training (used by predict + probabilities)."""
        values = np.asarray(image, dtype=float).flatten()           # 8x8 or 64 values -> one flat row of numbers
        if values.size != 64:                                        # an image must have exactly 64 pixels
            raise ValueError(f"an image needs 64 pixels, got {values.size}")
        if values.min() < 0 or values.max() > 16:                    # pixels must be 0-16 like the data
            raise ValueError("pixels must be between 0 and 16")
        return values.reshape(1, 64) / 16                            # ONE row, divided by 16 like in training

    def predict(self, image):
        """The digit (int) the network reads in ONE image (an 8x8 array or 64 values, 0-16).

        Raises:
            RuntimeError: if fit() was not called
            ValueError: if the image is not 64 values or has pixels outside 0-16
        """
        self.check_fitted()                                          # RuntimeError if fit() was not called
        row = self._prepare(image)                                   # same shape and scale as in training
        return int(self.net_.predict(row)[0])                        # [0] = the answer for our one row, int() = plain number

    def probabilities(self, image):
        """Series (index 0-9): how sure the network is about each digit for ONE image, 3 decimals.

        Raises:
            RuntimeError: if fit() was not called
            ValueError: like predict()
        """
        self.check_fitted()                                          # RuntimeError if fit() was not called
        row = self._prepare(image)                                   # same shape and scale as in training
        probs = self.net_.predict_proba(row)[0]                      # 10 numbers, one per digit, they add up to 1
        return pd.Series(probs, index=range(10), name="probability").round(3)

    def confusion(self):
        """DataFrame 10 x 10 on the test images: rows "real 0"..."real 9", columns "read 0"..."read 9".

        Raises:
            RuntimeError: if fit() was not called
        """
        self.check_fitted()                                          # RuntimeError if fit() was not called
        predicted = self.net_.predict(self.X_test_ / 16)             # what the network reads in every test image
        matrix = confusion_matrix(self.y_test_, predicted)           # counts: real digit (row) vs read digit (column)
        return pd.DataFrame(matrix,
                            index=[f"real {d}" for d in range(10)],  # row names
                            columns=[f"read {d}" for d in range(10)])  # column names

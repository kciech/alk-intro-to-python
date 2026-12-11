"""Group 3 (w01) - early_stop: how long should a neural network learn? A learning curve epoch by epoch on the Titanic.

Authors: Adrian, Filip, Arda
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from ml_base import Analysis, titanic_split


class TrainingCurve(Analysis):
    """Trains a neural network on the Titanic one epoch at a time and records train / validation accuracy after every epoch.

    The data is split three ways: train (learn), validation (choose when to stop), test (the exam - only reported, never used to choose).

    Usage:
        curve = TrainingCurve(titanic, hidden=(256, 256), epochs=300).fit()
        curve.results_          # DataFrame: index epoch, columns train_accuracy, val_accuracy
        curve.best_epoch()      # e.g. 12
        curve.report()          # {"best_epoch", "val_accuracy", "test_at_best", "test_at_end", "train_at_end"}
        curve.plot()
    """
    required_columns = ["survived", "pclass", "sex", "age", "sibsp", "parch", "fare", "embarked"]

    def __init__(self, data, hidden=(256, 256), epochs=300):
        """
        Args:
            data: the Titanic table (load_titanic())
            hidden: sizes of the hidden layers, a tuple of positive ints, e.g. (256, 256) or (16,)
            epochs: how many epochs to train, an int >= 1

        Raises:
            TypeError: data is not a DataFrame (from Analysis)
            ValueError: a required column is missing, epochs is not an int >= 1, or hidden is not a tuple of positive ints
        """
        super().__init__(data)                       # FIRST: the checks of Analysis
        if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 1:
            raise ValueError(f"epochs must be a whole number >= 1, got {epochs!r}")
        if not isinstance(hidden, tuple) or len(hidden) == 0 or \
                not all(isinstance(h, int) and not isinstance(h, bool) and h > 0 for h in hidden):
            raise ValueError(f"hidden must be a tuple of positive ints, e.g. (256, 256), got {hidden!r}")
        self.hidden = hidden
        self.epochs = epochs

    def fit(self):
        """Train the network epoch by epoch.

        1. titanic_split(self.data) -> rest + TEST (25%)
        2. the rest -> train + VALIDATION (train_test_split, test_size=0.25, random_state=0)
        3. StandardScaler fitted on the train part only
        4. every epoch: one partial_fit on train, then the accuracy on train, validation and test

        Stores:
            self.results_     DataFrame index `epoch` (1, 2, ...), columns train_accuracy, val_accuracy (3 decimals)
            self.test_scores_ Series index `epoch`: test accuracy (NOT used for choosing the epoch)
        Returns:
            self
        """
        X_rest, X_test, y_rest, y_test = titanic_split(self.data)
        X_train, X_val, y_train, y_val = train_test_split(X_rest, y_rest, test_size=0.25, random_state=0)
        self.n_train_, self.n_val_, self.n_test_ = len(X_train), len(X_val), len(X_test)

        scaler = StandardScaler().fit(X_train)          # learned from the TRAIN part only
        X_train, X_val, X_test = scaler.transform(X_train), scaler.transform(X_val), scaler.transform(X_test)

        net = MLPClassifier(hidden_layer_sizes=self.hidden, random_state=0)
        rows, test_scores = [], []
        for epoch in range(1, self.epochs + 1):
            net.partial_fit(X_train, y_train, classes=[0, 1])      # = ONE more epoch (fit() would start again)
            rows.append({"epoch": epoch,
                         "train_accuracy": net.score(X_train, y_train),
                         "val_accuracy": net.score(X_val, y_val)})
            test_scores.append(net.score(X_test, y_test))

        self.results_ = pd.DataFrame(rows).set_index("epoch").round(3)
        self.test_scores_ = pd.Series(test_scores, index=self.results_.index, name="test_accuracy").round(3)
        return self

    def best_epoch(self):
        """The (first) epoch with the highest validation accuracy, as an int.

        Raises:
            RuntimeError: if fit() was not called
        """
        self.check_fitted()
        return int(self.results_["val_accuracy"].idxmax())          # idxmax gives the FIRST maximum

    def report(self):
        """A summary dict:
        {"best_epoch", "val_accuracy" (at the best epoch), "test_at_best", "test_at_end", "train_at_end"}

        Raises:
            RuntimeError: if fit() was not called
        """
        self.check_fitted()
        best = self.best_epoch()
        return {
            "best_epoch": best,
            "val_accuracy": float(self.results_.loc[best, "val_accuracy"]),
            "test_at_best": float(self.test_scores_[best]),
            "test_at_end": float(self.test_scores_.iloc[-1]),
            "train_at_end": float(self.results_["train_accuracy"].iloc[-1]),
        }

    def plot(self):
        """Train and validation accuracy per epoch, with a dashed line at the best epoch. Returns the matplotlib Axes.

        Raises:
            RuntimeError: if fit() was not called
        """
        self.check_fitted()
        _, ax = plt.subplots(figsize=(8, 4))
        self.results_.plot(ax=ax)
        ax.axvline(self.best_epoch(), linestyle="--", color="gray", label=f"best epoch ({self.best_epoch()})")
        ax.set_xlabel("epoch")
        ax.set_ylabel("accuracy")
        ax.set_title(f"Learning curve - network {self.hidden}")
        ax.legend()
        return ax

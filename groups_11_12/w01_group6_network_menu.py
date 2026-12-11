"""Group 6 (w01) - network_menu: compare neural networks by weights, size, accuracy, and speed.

Authors: Mati, Adrian, Filip
"""
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ml_base import FASHION_LABELS, ImageAnalysis


class NetworkMenu(ImageAnalysis):
    """Compare several trained image-classification networks on size, accuracy, and speed.

    Usage:
        menu = NetworkMenu(X_test, y_test, {"dense16": d16, "cnn8": c8}).fit()
        menu.results_
        menu.cheapest(0.85)
        menu.accuracy_per_kind()
        menu.plot()
    """

    def __init__(self, images, labels, networks):
        """Initialize the network menu with test photos, labels, and at least two loaded networks.

        Args:
            images: NumPy array of photos with shape (n, 28, 28).
            labels: 1-D sequence or array of integer labels (0-9) matching `images`.
            networks: dict mapping network name (str) -> loaded NumpyNetwork (at least 2).

        Raises:
            TypeError: if `images` is not a NumPy array, `networks` is not a dict, or any
                network is not a valid loaded network.
            ValueError: if `images` is empty, shape/labels mismatch, or fewer than 2 networks.
        """
        super().__init__(images, labels)
        if len(self.images) == 0:
            raise ValueError("images must contain at least one photo")
        if not isinstance(networks, dict):
            raise TypeError("networks must be a dict mapping names to loaded networks")
        if len(networks) < 2:
            raise ValueError("networks must contain at least 2 networks")
        checked = {}
        for name, net in networks.items():
            if not isinstance(name, str) or not name.strip():
                raise ValueError("every network name must be a non-empty string")
            checked[name] = self.check_network(net)
        self.networks = checked
        self.predictions_ = None

    def fit(self):
        """Evaluate and time every network on `self.images`, saving the menu in `self.results_`.

        Returns:
            self: the fitted NetworkMenu instance.
        """
        rows = []
        predictions = {}
        n_photos = len(self.images)
        for name, net in self.networks.items():
            start = time.perf_counter()
            preds = net.predict(self.images)
            elapsed_s = time.perf_counter() - start
            accuracy = round(float((preds == self.labels).mean()), 3)
            ms_per_1000 = round(elapsed_s * 1000.0 * (1000.0 / n_photos), 2)
            rows.append({
                "network": name,
                "weights": int(net.n_params),
                "file_kb": int(net.file_kb),
                "accuracy": accuracy,
                "ms_per_1000": ms_per_1000,
            })
            predictions[name] = preds

        self.predictions_ = predictions
        self.results_ = pd.DataFrame(rows).set_index("network").sort_values("weights")
        return self

    def cheapest(self, min_accuracy):
        """Return the name of the network with the fewest weights reaching `min_accuracy`, or None.

        Args:
            min_accuracy: float in (0, 1] specifying the minimum required accuracy.

        Raises:
            RuntimeError: if `fit()` has not been called yet.
            TypeError: if `min_accuracy` is not a number.
            ValueError: if `min_accuracy` is not in (0, 1].
        """
        self.check_fitted()
        if isinstance(min_accuracy, bool) or not isinstance(min_accuracy, (int, float, np.number)):
            raise TypeError("min_accuracy must be a number in (0, 1]")
        target = float(min_accuracy)
        if np.isnan(target) or not (0.0 < target <= 1.0):
            raise ValueError("min_accuracy must be in (0, 1]")
        qualifying = self.results_[self.results_["accuracy"] >= target]
        if qualifying.empty:
            return None
        return str(qualifying.index[0])

    def accuracy_per_kind(self):
        """Return a DataFrame of per-kind accuracy (rows = 10 kinds, columns = networks).

        Raises:
            RuntimeError: if `fit()` has not been called yet.
        """
        self.check_fitted()
        kind_names = np.array(FASHION_LABELS)[self.labels]
        table = {}
        for name in self.results_.index:
            correct = (self.predictions_[name] == self.labels).astype(float)
            per_kind = pd.Series(correct).groupby(kind_names).mean().reindex(FASHION_LABELS).round(3)
            table[name] = per_kind
        df = pd.DataFrame(table, index=FASHION_LABELS)
        df.index.name = "kind"
        return df

    def read_one(self, image):
        """Predict one (28, 28) photo with every network in the menu.

        Args:
            image: NumPy array of shape (28, 28).

        Returns:
            pd.DataFrame indexed by network name with columns `prediction` and `confidence`.

        Raises:
            RuntimeError: if `fit()` has not been called yet.
            TypeError: if `image` is not a NumPy array.
            ValueError: if `image` does not have shape (28, 28).
        """
        self.check_fitted()
        if not isinstance(image, np.ndarray):
            raise TypeError("image must be a NumPy array of shape (28, 28)")
        if image.shape != (28, 28):
            raise ValueError(f"image must have shape (28, 28), got {image.shape}")
        rows = []
        for name in self.results_.index:
            probs = self.networks[name].predict_proba(image)[0]
            label_idx = int(np.argmax(probs))
            rows.append({
                "network": name,
                "prediction": FASHION_LABELS[label_idx],
                "confidence": round(float(probs[label_idx]), 3),
            })
        return pd.DataFrame(rows).set_index("network")

    def plot(self, ax=None):
        """Plot test accuracy against number of weights on a log x-axis, with network labels.

        Args:
            ax: optional matplotlib Axes to draw into.

        Returns:
            matplotlib.axes.Axes: the axes containing the plot.

        Raises:
            RuntimeError: if `fit()` has not been called yet.
        """
        self.check_fitted()
        if ax is None:
            _, ax = plt.subplots(figsize=(7, 4))
        x = self.results_["weights"]
        y = self.results_["accuracy"]
        ax.scatter(x, y, s=80, zorder=3)
        ax.set_xscale("log")
        for name, row in self.results_.iterrows():
            ax.annotate(name, (row["weights"], row["accuracy"]),
                        textcoords="offset points", xytext=(6, 6), fontsize=9)
        ax.margins(x=0.25, y=0.18)
        ax.set(xlabel="Weights (log scale)", ylabel="Test accuracy",
               title="Network menu: accuracy vs number of weights")
        ax.grid(True, which="both", alpha=0.3)
        return ax

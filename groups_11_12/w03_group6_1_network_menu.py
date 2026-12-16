"""Group 6.1 (w03) - network_menu: which trained network is good enough - and cheapest for our free server?

The networks are trained with Keras in the notebook (Step 0) and saved as .npz files.
This module only lets the loaded networks read the test photos and compares them: number of weights, file size,
accuracy and reading time - NumPy only, no Keras.

Authors: Jan, Lena
"""
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from ml_base import FASHION_LABELS, ImageAnalysis      # NO keras here - the website has none


class NetworkMenu(ImageAnalysis):
    """Compare several trained networks on the same photos: how big, how good, how fast - and pick the cheapest good one.

    "Cheapest" = the fewest weights (the numbers the network learned; they decide how big the file is).

    Args:
        images:   NumPy array (number of photos, 28, 28), pixels 0-255 - the TEST photos, e.g. X_test
        labels:   one label 0-9 per photo, e.g. y_test
        networks: dict {name: network from load_network(...)}, e.g.
                  {"dense16": ..., "dense256": ..., "cnn8": ..., "cnn32": ...} - at least 2 networks

    Raises:
        TypeError:  images is not a NumPy array, networks is not a dict, or a value is not a loaded network
        ValueError: wrong shape of images / labels, no photos, or fewer than 2 networks

    Usage:
        networks = {"dense16": load_network("groups_11_12/w03_group6_1/w03_group6_dense16.npz"),
                    "cnn8": load_network("groups_11_12/w03_group6_1/w03_group6_cnn8.npz")}
        model = NetworkMenu(X_test, y_test, networks).fit()
        model.results_                # the menu: one row per network - weights, file_kb, accuracy, ms_per_1000
        model.cheapest(0.85)          # the name of the smallest network with at least 85% - or None
        model.accuracy_per_kind()     # rows = the 10 kinds, columns = the networks
        model.plot()                  # accuracy over the number of weights
    """

    def __init__(self, images, labels, networks):
        super().__init__(images, labels)               # FIRST: the checks of ImageAnalysis + self.images, self.labels, self.results_
        if len(self.images) == 0:
            raise ValueError("images is empty - give at least one photo")
        if not isinstance(networks, dict):
            raise TypeError('networks must be a dict {name: network}, e.g. {"dense16": ..., "cnn8": ...}')
        if len(networks) < 2:
            raise ValueError(f"a menu needs at least 2 networks to compare, got {len(networks)}")
        self.networks = {}
        for name, network in networks.items():
            self.networks[name] = self.check_network(network)      # TypeError if it is not a loaded network

    def fit(self):
        """Let every network read all photos, time it, and build the menu.

        Stores in self.results_ a DataFrame, index = network name, SORTED BY weights (the cheapest first), columns:
            weights     - how many numbers the network learned (network.n_params)
            file_kb     - the size of its .npz file in KB
            accuracy    - the share of self.images it reads right (3 decimals)
            ms_per_1000 - milliseconds it needs to read 1,000 photos (measured on THIS computer - a server is slower)
        Also stores self.predictions_ = {name: the label the network reads for every photo}.

        Returns:
            self
        """
        rows, self.predictions_ = {}, {}
        for name, network in self.networks.items():
            start = time.perf_counter()
            predictions = network.predict(self.images)                 # the label for every photo
            seconds = time.perf_counter() - start
            self.predictions_[name] = predictions
            rows[name] = {"weights": int(network.n_params),
                          "file_kb": network.file_kb,
                          "accuracy": round(float((predictions == self.labels).mean()), 3),
                          "ms_per_1000": round(seconds * 1000 / len(self.images) * 1000, 1)}   # s -> ms, per photo -> per 1,000
        table = pd.DataFrame.from_dict(rows, orient="index").sort_values("weights", kind="stable")
        table.index.name = "network"
        self.results_ = table
        return self

    def cheapest(self, min_accuracy):
        """The name of the network with the FEWEST weights whose accuracy (3 decimals) is at least `min_accuracy`.

        Args:
            min_accuracy: a share, more than 0 and at most 1 - e.g. 0.85 for 85%

        Returns:
            the name (str) - or None if no network is that good

        Raises:
            RuntimeError: if fit() was not called
            ValueError:   if min_accuracy is not a number in (0, 1] (85 instead of 0.85, 0, a text, True, ...)
        """
        self.check_fitted()
        if isinstance(min_accuracy, bool) or not isinstance(min_accuracy, (int, float, np.integer, np.floating)):
            raise ValueError(f"min_accuracy must be a number, e.g. 0.85 - got {min_accuracy!r}")
        if not 0 < min_accuracy <= 1:
            raise ValueError(f"min_accuracy must be a share: more than 0 and at most 1 (0.85 = 85%), got {min_accuracy}")
        good_enough = self.results_[self.results_["accuracy"] >= min_accuracy]     # results_ is sorted by weights
        if len(good_enough) == 0:
            return None
        return good_enough.index[0]

    def accuracy_per_kind(self):
        """The accuracy of every network on every kind of clothes.

        Returns:
            DataFrame: rows = the 10 kinds (T-shirt/top ... Ankle boot), columns = the networks (the cheapest first),
            values = the share of the photos of that kind the network reads right (3 decimals; NaN if there is no photo of a kind)

        Raises:
            RuntimeError: if fit() was not called
        """
        self.check_fitted()
        table = pd.DataFrame(index=pd.Index(FASHION_LABELS, name="kind"), columns=list(self.results_.index), dtype=float)
        for name in table.columns:
            right = self.predictions_[name] == self.labels
            for label, kind in enumerate(FASHION_LABELS):
                of_this_kind = self.labels == label
                if of_this_kind.any():
                    table.loc[kind, name] = right[of_this_kind].mean()
        return table.round(3)

    def plot(self, ax=None):
        """Draw the menu: accuracy over the number of weights (log x axis), one labelled point per network.

        Args:
            ax: a matplotlib Axes to draw on (None = a new figure)

        Returns:
            the matplotlib Axes (on a page: st.pyplot(model.plot().figure))

        Raises:
            RuntimeError: if fit() was not called
        """
        self.check_fitted()
        if ax is None:
            _, ax = plt.subplots(figsize=(6.5, 3.8), layout="constrained")
        ax.plot(self.results_["weights"], self.results_["accuracy"], "o", markersize=9)
        for name, row in self.results_.iterrows():
            ax.annotate(name, (row["weights"], row["accuracy"]), textcoords="offset points", xytext=(8, -4))
        ax.set_xscale("log")                                             # 13,000 and 200,000 weights fit on one chart
        ax.margins(x=0.25, y=0.2)
        ax.set_xlabel("number of weights (log scale)")
        ax.set_ylabel("accuracy on the photos")
        ax.set_title("Is bigger better?")
        ax.grid(alpha=0.3)
        return ax

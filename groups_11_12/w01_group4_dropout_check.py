"""Group 4 (w01) - dropout_check: with few photos, when does a CNN start to memorise - and does Dropout stop it?

Authors: Ege, Arda, Doruk
"""
import numbers

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ml_base import ImageAnalysis      # NO keras here - the website has none


class OverfitCheck(ImageAnalysis):
    """Compare the learning curves of networks trained on few photos (e.g. without and with Dropout).

    Every network must carry its learning curve (saved with save_network(..., history=...)): the training
    accuracy and the validation accuracy after every epoch. The test accuracy is measured on `images`,
    photos the networks have never seen.

    Usage:
        check = OverfitCheck(X_test, y_test, {"no dropout": few, "dropout 0.5": drop}).fit()
        check.results_                       # one row per network: best epoch, gap at the end, test accuracy
        check.curves("no dropout")           # train / validation accuracy per epoch
        check.at_epoch("dropout 0.5", 10)    # {"train", "val", "gap"} after 10 epochs
        check.plot("no dropout")             # the learning curve

    Args:
        images: NumPy array (n, 28, 28), pixels 0-255 - the TEST photos
        labels: NumPy array of n labels 0-9
        networks: dict {name: network from load_network()}, at least one

    Raises:
        TypeError:  images is not a NumPy array (from ImageAnalysis); networks is not a dict;
                    a value is not a loaded network
        ValueError: wrong shape / labels (from ImageAnalysis); an empty dict;
                    a network without a learning curve ("accuracy" and "val_accuracy" in network.history)
    """

    def __init__(self, images, labels, networks):
        super().__init__(images, labels)               # FIRST: the checks of ImageAnalysis + self.images, self.labels
        if not isinstance(networks, dict):
            raise TypeError(f"networks must be a dict {{name: network}}, got {type(networks).__name__}")
        if not networks:
            raise ValueError("networks must contain at least one network")
        self.networks = {}
        for name, network in networks.items():
            network = self.check_network(network)      # TypeError if it is not a loaded network
            if not {"accuracy", "val_accuracy"} <= set(network.history):
                raise ValueError(f"network {name!r} has no learning curve - save it with "
                                 f"save_network(..., history=history)")
            self.networks[name] = network

    def _check_name(self, name):
        if name not in self.networks:
            raise ValueError(f"unknown network {name!r} - use one of {list(self.networks)}")

    def curves(self, name):
        """The learning curve of network `name`, read from its saved history (works without fit()).

        Returns:
            DataFrame, index `epoch` (1, 2, ...), columns `train_accuracy`, `val_accuracy` (3 decimals)

        Raises:
            ValueError: unknown name
        """
        self._check_name(name)
        history = self.networks[name].history
        table = pd.DataFrame({"train_accuracy": history["accuracy"], "val_accuracy": history["val_accuracy"]})
        table.index = pd.RangeIndex(1, len(table) + 1, name="epoch")
        return table.round(3)

    def fit(self):
        """One row per network: when it was best on the validation photos, how big the gap is at the end,
        and its accuracy on the TEST photos (`images`).

        self.results_ = DataFrame, index = network name, columns
            best_epoch    - the (first) epoch with the highest validation accuracy
            val_at_best   - the validation accuracy at that epoch
            train_at_end  - the training accuracy after the last epoch
            val_at_end    - the validation accuracy after the last epoch
            gap_at_end    - train_at_end - val_at_end (big = it memorised the training photos)
            test_accuracy - the accuracy on `images` (photos the network has never seen)
        (3 decimals). Returns self.
        """
        rows = {}
        for name, network in self.networks.items():
            curve = self.curves(name)
            best = int(curve["val_accuracy"].idxmax())             # idxmax = the FIRST epoch with the maximum
            right = network.predict(self.images) == self.labels
            rows[name] = {
                "best_epoch": best,
                "val_at_best": curve.loc[best, "val_accuracy"],
                "train_at_end": curve["train_accuracy"].iloc[-1],
                "val_at_end": curve["val_accuracy"].iloc[-1],
                "gap_at_end": curve["train_accuracy"].iloc[-1] - curve["val_accuracy"].iloc[-1],
                "test_accuracy": float(right.mean()),
            }
        self.results_ = pd.DataFrame(rows).T.round(3)
        self.results_["best_epoch"] = self.results_["best_epoch"].astype(int)
        self.results_.index.name = "network"
        return self

    def at_epoch(self, name, epoch):
        """Train and validation accuracy of network `name` after `epoch` epochs.

        Returns:
            dict {"train", "val", "gap"} (gap = train - val, 3 decimals)

        Raises:
            RuntimeError: fit() was not called
            ValueError:   unknown name; epoch is not a whole number between 1 and the number of epochs
        """
        self.check_fitted()
        curve = self.curves(name)
        if isinstance(epoch, bool) or not isinstance(epoch, numbers.Integral) or not 1 <= epoch <= len(curve):
            raise ValueError(f"epoch must be a whole number between 1 and {len(curve)}, got {epoch!r}")
        train, val = curve.loc[int(epoch), "train_accuracy"], curve.loc[int(epoch), "val_accuracy"]
        return {"train": float(train), "val": float(val), "gap": round(float(train - val), 3)}

    def plot(self, name, ax=None):
        """The learning curve of network `name`: training = dots, validation = a line,
        a dashed line at the best epoch. Returns the matplotlib Axes.

        Raises:
            RuntimeError: fit() was not called
            ValueError:   unknown name
        """
        self.check_fitted()
        curve = self.curves(name)
        best = self.results_.loc[name, "best_epoch"]
        if ax is None:
            _, ax = plt.subplots(figsize=(6, 3))
        ax.plot(curve.index, curve["train_accuracy"], "o", markersize=4, label="training")
        ax.plot(curve.index, curve["val_accuracy"], "-", label="validation")
        ax.axvline(best, linestyle="--", color="grey", label=f"best epoch ({best})")
        ax.set(title=name, xlabel="epoch", ylabel="accuracy", ylim=(0.5, 1.0))
        ax.legend(loc="lower right", fontsize=8)
        return ax

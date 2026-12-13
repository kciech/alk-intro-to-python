"""Group 4 (w03) - dropout_check: when does a CNN trained on few photos start to memorise, and does Dropout help?

Authors: Łukasz, Alexandre, Dzmitry
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from ml_base import ImageAnalysis      # NO keras here - the website has none


class OverfitCheck(ImageAnalysis):
    """Compare the learning curves of networks trained on few photos (e.g. with and without Dropout).

    Every network must be saved WITH its learning curve (network.history has "accuracy" and "val_accuracy").

    Usage:
        model = OverfitCheck(X_test, y_test, {"no dropout": few, "dropout 0.5": drop}).fit()
        model.results_                         # one row per network: best epoch, gap at the end, test accuracy
        model.curves("no dropout")             # train / validation accuracy per epoch
        model.at_epoch("dropout 0.5", 10)      # {"train", "val", "gap"} after 10 epochs
        model.plot("no dropout")               # the learning curve as a picture
    """

    def __init__(self, images, labels, networks):
        """images, labels: the test photos (n, 28, 28) and their labels; networks: dict {name: loaded network}.

        Raises:
            TypeError: networks is not a dict, or a value is not a loaded network
            ValueError: networks is empty, or a network has no learning curve ("accuracy" + "val_accuracy")
        """
        super().__init__(images, labels)
        if not isinstance(networks, dict):
            raise TypeError('networks must be a dict, e.g. {"no dropout": few, "dropout 0.5": drop}')
        if len(networks) == 0:
            raise ValueError("networks must contain at least one network")
        for name, network in networks.items():
            self.check_network(network)
            if "accuracy" not in network.history or "val_accuracy" not in network.history:
                raise ValueError(f"network {name!r} has no learning curve - save it with save_network(..., history=history)")
        self.networks = dict(networks)

    def _check_name(self, name):
        if name not in self.networks:
            raise ValueError(f"unknown network {name!r} - choose one of {list(self.networks)}")

    def curves(self, name):
        """DataFrame of one network's learning curve.

        Index `epoch` (1, 2, ...), columns `train_accuracy`, `val_accuracy` (3 decimals), taken from network.history.

        Raises:
            RuntimeError: if fit() was not called
            ValueError: unknown network name
        """
        self.check_fitted()
        self._check_name(name)
        history = self.networks[name].history
        n = len(history["accuracy"])
        table = pd.DataFrame({"train_accuracy": history["accuracy"], "val_accuracy": history["val_accuracy"]},
                             index=pd.RangeIndex(1, n + 1, name="epoch"))
        return table.round(3)

    def fit(self):
        """One summary row per network -> self.results_ (DataFrame, index = network name).

        Columns: best_epoch (the FIRST epoch with the highest validation accuracy), val_at_best, train_at_end,
        val_at_end, gap_at_end (train - validation after the last epoch), test_accuracy (on self.images,
        photos the network has never seen). 3 decimals. Returns self.
        """
        rows = {}
        for name, network in self.networks.items():
            history = network.history
            train = np.array(history["accuracy"])
            val = np.array(history["val_accuracy"])
            best = int(np.argmax(val)) + 1                      # argmax gives the FIRST maximum; epochs start at 1
            test_accuracy = (network.predict(self.images) == self.labels).mean()
            rows[name] = {"best_epoch": best,
                          "val_at_best": val[best - 1],
                          "train_at_end": train[-1],
                          "val_at_end": val[-1],
                          "gap_at_end": train[-1] - val[-1],
                          "test_accuracy": test_accuracy}
        self.results_ = pd.DataFrame(rows).T.round(3)
        self.results_["best_epoch"] = self.results_["best_epoch"].astype(int)
        return self

    def at_epoch(self, name, epoch):
        """dict {"train", "val", "gap"} of network `name` after `epoch` epochs (3 decimals).

        Raises:
            RuntimeError: if fit() was not called
            ValueError: unknown name, or epoch not a whole number from 1 to the number of epochs
        """
        self.check_fitted()
        table = self.curves(name)
        if isinstance(epoch, bool) or not isinstance(epoch, (int, np.integer)) or not 1 <= epoch <= len(table):
            raise ValueError(f"epoch must be a whole number from 1 to {len(table)}, got {epoch!r}")
        train, val = table.loc[epoch, "train_accuracy"], table.loc[epoch, "val_accuracy"]
        return {"train": float(train), "val": float(val), "gap": round(float(train - val), 3)}

    def plot(self, name, ax=None):
        """The learning curve of network `name`: training = dots, validation = a line,
        a dashed line at the best epoch. Returns the Axes.
        """
        self.check_fitted()
        table = self.curves(name)
        if ax is None:
            _, ax = plt.subplots(figsize=(6, 3.5))
        ax.plot(table.index, table["train_accuracy"], "o", label="training")
        ax.plot(table.index, table["val_accuracy"], "-", label="validation")
        best = self.results_.loc[name, "best_epoch"]
        ax.axvline(best, linestyle="--", color="gray", label=f"best epoch ({best})")
        ax.set_xlabel("epoch")
        ax.set_ylabel("accuracy")
        ax.set_title(name)
        ax.legend()
        return ax

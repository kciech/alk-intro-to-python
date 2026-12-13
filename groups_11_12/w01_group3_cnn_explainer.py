"""Group 3 (w01) - cnn_explainer: where in a photo does a trained CNN look? (occlusion maps + feature maps).

Authors: Maciej, Itan, Oskar
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from ml_base import FASHION_LABELS, ImageAnalysis, show_image      # NO keras here - the website has none


class CNNExplainer(ImageAnalysis):
    """Shows WHERE in a photo a trained CNN looks, with occlusion.

    Occlusion: cover one square of the photo with black (0) and measure how much the probability of the
    photo's REAL kind drops. A big drop = this square mattered for the decision.

    Usage:
        model = CNNExplainer(X_test, y_test, network, patch=4, per_kind=20).fit()
        model.importance(5)              # 7 x 7 map for photo 5
        model.hot_squares("Sneaker")     # the 3 most important squares of the average sneaker map
        model.mistakes()                 # indices of the photos the network reads wrong
        model.feature_maps(5)            # what the 16 filters of the first Conv2D layer see in photo 5
        model.plot(5)                    # photo + its map + the average map of its kind

    Attributes after fit():
        predictions_ : array, the label the network reads for every photo
        results_     : dict {kind name: average importance map (28/patch x 28/patch)}
    """

    SIZE = 28                                            # the photos are 28 x 28 pixels

    def __init__(self, images, labels, network, patch=4, per_kind=20):
        """Check the arguments and store them.

        Args:
            images:   NumPy array (n, 28, 28), pixels 0-255 (e.g. X_test)
            labels:   the real labels 0-9, one per photo (e.g. y_test)
            network:  a network from load_network() that has at least one Conv2D layer
            patch:    side of the covered square in pixels; must divide 28 (1, 2, 4, 7, 14 or 28)
            per_kind: how many photos of every kind fit() explains (the first ones of each kind), int >= 1

        Raises:
            TypeError:  images is not a NumPy array, or network is not a loaded network
            ValueError: wrong shapes, patch does not divide 28, per_kind < 1, or no Conv2D layer in the network
        """
        super().__init__(images, labels)               # FIRST: the checks of ImageAnalysis + self.images, self.labels, self.results_
        if self.images.shape[1:] != (self.SIZE, self.SIZE):
            raise ValueError(f"every photo must be 28 x 28 pixels, got {self.images.shape[1:]}")
        self.network = self.check_network(network)     # TypeError if it is not a loaded network
        if not any(layer["kind"] == "Conv2D" for layer in self.network.layers):
            raise ValueError("the network has no Conv2D layer - CNNExplainer needs a CNN")
        if not isinstance(patch, (int, np.integer)) or isinstance(patch, bool) or patch < 1 or self.SIZE % patch != 0:
            raise ValueError(f"patch must be a whole number that divides 28 (1, 2, 4, 7, 14, 28), got {patch!r}")
        if not isinstance(per_kind, (int, np.integer)) or isinstance(per_kind, bool) or per_kind < 1:
            raise ValueError(f"per_kind must be a whole number >= 1, got {per_kind!r}")
        self.patch = int(patch)
        self.per_kind = int(per_kind)
        self.grid = self.SIZE // self.patch            # squares per row/column, e.g. 28 / 4 = 7
        # the number of the FIRST Conv2D layer (used by feature_maps)
        self.conv_layer = next(i for i, layer in enumerate(self.network.layers) if layer["kind"] == "Conv2D")

    def _check_index(self, index):
        """Raise ValueError if index is not a whole number 0 ... number of photos - 1."""
        if not isinstance(index, (int, np.integer)) or isinstance(index, bool) or not 0 <= index < len(self.images):
            raise ValueError(f"index must be a whole number from 0 to {len(self.images) - 1}, got {index!r}")

    def _occlusion_map(self, index):
        """The importance map of photo `index` (no fit() needed - used by fit() and importance())."""
        image = self.images[index]
        real = self.labels[index]
        p, n = self.patch, self.grid
        covered = np.repeat(image[np.newaxis], n * n, axis=0)        # n*n copies of the photo, e.g. 49
        for k in range(n * n):
            row, col = divmod(k, n)
            covered[k, row * p:(row + 1) * p, col * p:(col + 1) * p] = 0   # cover square k with black
        batch = np.concatenate([image[np.newaxis], covered])         # the photo itself + the 49 covered copies
        probability = self.network.predict_proba(batch)[:, real]     # ONE predict_proba call
        before, after = probability[0], probability[1:]
        return (before - after).reshape(n, n)

    def fit(self):
        """Read every photo and compute the AVERAGE importance map of every kind.

        For every kind, the first `per_kind` photos of that kind are explained with importance()
        and their maps are averaged. Kinds with no photo in `images` are left out.
        Stores self.predictions_ and self.results_ = {kind name: average map}. Returns self.
        """
        self.predictions_ = self.network.predict(self.images)        # the label the network reads for every photo
        maps = {}
        for label, name in enumerate(FASHION_LABELS):
            indices = np.flatnonzero(self.labels == label)[:self.per_kind]
            if len(indices) > 0:
                maps[name] = np.mean([self._occlusion_map(i) for i in indices], axis=0)
        self.results_ = maps
        return self

    def importance(self, index):
        """The importance map of ONE photo: a 2-D array (28/patch, 28/patch), e.g. 7 x 7.

        Each value = probability of the photo's REAL kind before covering minus after covering that square.
        Big positive = the square mattered; about 0 = no effect; negative = covering it made the network MORE sure.

        Raises:
            RuntimeError: if fit() was not called
            ValueError:   index is not a whole number inside 0 ... number of photos - 1
        """
        self.check_fitted()
        self._check_index(index)
        return self._occlusion_map(index)

    def hot_squares(self, name, k=3):
        """The k most important squares of the AVERAGE map of kind `name`.

        Returns a DataFrame with the columns row, col (0 = top / left) and importance (3 decimals), biggest first.

        Raises:
            RuntimeError: if fit() was not called
            ValueError:   unknown kind name, or k is not a whole number from 1 to the number of squares
        """
        self.check_fitted()
        if name not in self.results_:
            raise ValueError(f"unknown kind {name!r} - choose one of {list(self.results_)}")
        if not isinstance(k, (int, np.integer)) or isinstance(k, bool) or not 1 <= k <= self.grid ** 2:
            raise ValueError(f"k must be a whole number from 1 to {self.grid ** 2}, got {k!r}")
        a_map = self.results_[name]
        biggest = np.argsort(a_map, axis=None)[::-1][:k]              # positions of the k biggest values
        rows, cols = np.unravel_index(biggest, a_map.shape)
        return pd.DataFrame({"row": rows, "col": cols, "importance": a_map[rows, cols].round(3)})

    def mistakes(self):
        """A NumPy array of the indices of the photos the network reads WRONG.

        Raises:
            RuntimeError: if fit() was not called
        """
        self.check_fitted()
        return np.flatnonzero(self.predictions_ != self.labels)

    def feature_maps(self, index):
        """What the FIRST Conv2D layer outputs for photo `index`: array (26, 26, 16) - one 26 x 26 map per filter.

        Raises:
            RuntimeError: if fit() was not called
            ValueError:   index outside 0 ... number of photos - 1
        """
        self.check_fitted()
        self._check_index(index)
        return self.network.layer_output(self.images[index], self.conv_layer)[0]

    def plot(self, index):
        """Three pictures side by side: the photo · its importance map · the average map of its real kind.

        Red = covering this square lowered the probability of the real kind (= it mattered). Returns the figure.

        Raises:
            RuntimeError: if fit() was not called
            ValueError:   index outside 0 ... number of photos - 1
        """
        self.check_fitted()
        self._check_index(index)
        real = FASHION_LABELS[self.labels[index]]
        read = FASHION_LABELS[self.predictions_[index]]
        fig, axes = plt.subplots(1, 3, figsize=(8, 3.2))
        show_image(self.images[index], ax=axes[0], title=f"photo {index}\nreal: {real} · read: {read}")
        axes[1].imshow(self.importance(index), cmap="Reds", vmin=0)
        axes[1].set_title("this photo: where it looked", fontsize=9)
        if real in self.results_:
            axes[2].imshow(self.results_[real], cmap="Reds", vmin=0)
            axes[2].set_title(f"average map: {real}", fontsize=9)
        else:
            axes[2].text(0.5, 0.5, "no average map\nfor this kind", ha="center", va="center")
        for ax in axes[1:]:
            ax.set_xticks([])
            ax.set_yticks([])
        fig.tight_layout()
        return fig

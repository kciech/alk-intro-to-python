"""Group 5 (w03) - model_arena: compares four models that price cars, on the same cross-validation folds.

Authors: Wiktor, Filip, Jan, Mikołaj
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_val_score
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ml_base import Analysis

FEATURES = ("horsepower", "engine-size", "curb-weight", "city-mpg", "width")


class ModelArena(Analysis):
    """Compares four car-price models (baseline, linear, knn, neural_net) fairly: same data, same k folds.

    Usage:
        arena = ModelArena(cars).fit()
        arena.results_                 # mean and std of the MAE per model, best first
        arena.winner()                 # e.g. "knn"
        arena.clear_winner()           # is the win bigger than the noise of the folds?
        arena.predict("linear", **{"horsepower": 100, "engine-size": 120, "curb-weight": 2500,
                                   "city-mpg": 25, "width": 65})
    """
    required_columns = ["price"]
    MODEL_NAMES = ("baseline", "linear", "knn", "neural_net")

    def __init__(self, data, features=FEATURES, folds=5, scale_target=True):
        """
        Args:
            data: the cars table (load_cars()), must have a `price` column
            features: the columns used to predict the price (each must be a column of data)
            folds: number of cross-validation folds, an int >= 2
            scale_target: True = the neural net learns a scaled price (TransformedTargetRegressor);
                          False = it learns raw prices in USD (to show why scaling matters)

        Raises:
            ValueError: unknown feature, or folds is not an int >= 2
        """
        super().__init__(data)
        self.features = list(features)
        unknown = [f for f in self.features if f not in self.data.columns]
        if unknown:
            raise ValueError(f"unknown features {unknown} - they are not columns of the table")
        if not self.features:
            raise ValueError("give at least one feature")
        if isinstance(folds, bool) or not isinstance(folds, (int, np.integer)) or folds < 2:
            raise ValueError("folds must be an int >= 2")
        self.folds = int(folds)
        self.scale_target = scale_target

    def _make_models(self):
        """The four contestants (new, untrained objects) in a dict name -> model."""
        net = make_pipeline(StandardScaler(),
                            MLPRegressor(hidden_layer_sizes=(32,), max_iter=5000, random_state=0))
        if self.scale_target:
            net = TransformedTargetRegressor(regressor=net, transformer=StandardScaler())
        return {
            "baseline": DummyRegressor(),                                   # always the mean price
            "linear": LinearRegression(),
            "knn": make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=5)),
            "neural_net": net,
        }

    def fit(self):
        """Cross-validates the four models on the SAME KFold folds and trains each one on all cars.

        self.results_ = DataFrame, index = model name, columns mean_mae, std_mae (whole USD), best model first.
        self.scores_  = DataFrame, the MAE of every model in every fold (rows = folds).
        self.models_  = dict name -> model trained on all cars (used by predict()).
        Returns self.
        """
        clean = self.data.dropna(subset=self.features + ["price"])
        X, y = clean[self.features], clean["price"]
        self.n_cars_ = len(clean)
        kfold = KFold(n_splits=self.folds, shuffle=True, random_state=0)    # the same folds for every model

        scores, self.models_ = {}, {}
        for name, model in self._make_models().items():
            # scikit-learn maximises scores, so it returns MINUS the MAE -> multiply by -1
            scores[name] = -cross_val_score(model, X, y, cv=kfold, scoring="neg_mean_absolute_error")
            self.models_[name] = model.fit(X, y)                            # trained on all cars, for predict()

        self.scores_ = pd.DataFrame(scores)
        self.scores_.index = [f"fold {i + 1}" for i in range(self.folds)]
        results = pd.DataFrame({"mean_mae": self.scores_.mean(), "std_mae": self.scores_.std()})
        self.results_ = results.round().astype(int).sort_values("mean_mae")
        self.results_.index.name = "model"
        return self

    def winner(self):
        """The name of the model with the lowest mean MAE (str).

        Raises:
            RuntimeError: if fit() was not called
        """
        self.check_fitted()
        return self.results_.index[0]

    def clear_winner(self):
        """True if the second-best model's mean MAE is higher than the winner's by MORE than the winner's std.

        Raises:
            RuntimeError: if fit() was not called
        """
        self.check_fitted()
        best, second = self.results_.iloc[0], self.results_.iloc[1]
        return bool(second["mean_mae"] - best["mean_mae"] > best["std_mae"])

    def predict(self, model_name, **car):
        """The price (whole USD, int) of ONE car, from the model `model_name` trained on all cars.

        The feature names contain "-", so pass the car as a dict:  arena.predict("knn", **{"engine-size": 120, ...})

        Raises:
            RuntimeError: if fit() was not called
            ValueError: unknown model name, or a feature of the car is missing
        """
        self.check_fitted()
        if model_name not in self.models_:
            raise ValueError(f"unknown model {model_name!r} - choose one of {list(self.models_)}")
        missing = [f for f in self.features if f not in car]
        if missing:
            raise ValueError(f"the car is missing the features {missing}")
        one_car = pd.DataFrame([car])[self.features]                        # one row, the training column order
        return int(round(self.models_[model_name].predict(one_car)[0]))

    def plot(self):
        """Bar chart of mean_mae per model with std_mae as error bars. Returns the matplotlib Axes.

        Raises:
            RuntimeError: if fit() was not called
        """
        self.check_fitted()
        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.bar(self.results_.index, self.results_["mean_mae"], yerr=self.results_["std_mae"], capsize=6)
        ax.set_ylabel("mean absolute error (USD)")
        ax.set_title(f"Car price error, {self.folds}-fold cross-validation (lower = better)")
        return ax

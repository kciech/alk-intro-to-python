"""Group 2 (w01) - svm_tuner: can tuning an SVM beat last week's return model (logistic regression)?

Authors: Ege, Maksym, Antek
"""
import numbers

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from ml_base import Analysis

FEATURES = ("orders", "revenue", "recency_days", "tenure_days", "products")


class ReturnTuner(Analysis):
    """Tune an SVM (C and gamma) that predicts if a customer comes back, and compare it honestly.

    Target: `returned` (1 = bought again Sep - Dec 2011). Features are log1p-transformed (long tails),
    then scaled inside the pipeline. Settings are chosen by 5-fold cross-validation on the TRAINING
    part only; the test part (25%) is used once, in best().

    Usage:
        tuner = ReturnTuner(customers).fit()
        tuner.results_                 # grid of CV accuracies: rows C, columns gamma
        tuner.best()                   # winner vs logistic regression vs baseline on the test part
        tuner.accuracy(C=1, gamma=0.1) # CV accuracy of one setting
    """
    required_columns = ["returned"]

    def __init__(self, customers, features=FEATURES, C_values=(0.1, 1, 10, 100),
                 gamma_values=(0.01, 0.1, 1, 10)):
        """
        Args:
            customers (pd.DataFrame): load_customers() - must have `returned` and every feature
            features (tuple of str): the columns used as X
            C_values, gamma_values (tuple of numbers > 0): the grid to search

        Raises:
            TypeError: customers is not a DataFrame (from Analysis)
            ValueError: `returned` or a feature is not a column; empty feature list;
                        a C or gamma value that is not a positive number
        """
        super().__init__(customers)            # FIRST: checks of Analysis + self.data + self.results_ = None
        features = tuple(features)
        if not features:
            raise ValueError("features must contain at least one column")
        missing = [f for f in features if f not in self.data.columns]
        if missing:
            raise ValueError(f"unknown feature(s) {missing}; columns are {list(self.data.columns)}")
        for name, values in (("C_values", C_values), ("gamma_values", gamma_values)):
            if not values or any(isinstance(v, bool) or not isinstance(v, numbers.Real) or v <= 0
                                 for v in values):
                raise ValueError(f"{name} must be a non-empty list of positive numbers, got {values!r}")
        self.features = features
        self.C_values = tuple(C_values)
        self.gamma_values = tuple(gamma_values)

    def fit(self):
        """Grid-search C x gamma with 5-fold CV on the training part.

        X = np.log1p(features), y = returned; train_test_split(test_size=0.25, random_state=0).
        Keeps the GridSearchCV in self.search_ and the test part in self.X_test_, self.y_test_.
        self.results_ = DataFrame of mean CV accuracies: index C, columns gamma (3 decimals).
        Returns self.
        """
        X = np.log1p(self.data[list(self.features)])
        y = self.data["returned"]
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0)
        self.X_train_, self.X_test_, self.y_train_, self.y_test_ = X_train, X_test, y_train, y_test

        grid = {"svc__C": list(self.C_values), "svc__gamma": list(self.gamma_values)}
        self.search_ = GridSearchCV(make_pipeline(StandardScaler(), SVC()), grid, cv=5)
        self.search_.fit(X_train, y_train)

        cv = pd.DataFrame(self.search_.cv_results_)
        table = cv.pivot_table(index="param_svc__C", columns="param_svc__gamma", values="mean_test_score")
        table.index.name, table.columns.name = "C", "gamma"
        self.results_ = table.round(3)
        return self

    def best(self):
        """The winner next to a simple model and the baseline - all on the SAME test part.

        Returns:
            dict: {"C", "gamma": the best setting (by CV),
                   "cv_accuracy": its mean CV accuracy,
                   "test_accuracy": its accuracy on the test part (used once),
                   "logistic_accuracy": scaled LogisticRegression on the same split,
                   "baseline_accuracy": DummyClassifier (always the most frequent answer)}
            accuracies rounded to 3 decimals

        Raises:
            RuntimeError: if fit() was not called
        """
        self.check_fitted()
        logistic = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        logistic.fit(self.X_train_, self.y_train_)
        baseline = DummyClassifier().fit(self.X_train_, self.y_train_)
        params = self.search_.best_params_
        return {
            "C": params["svc__C"],
            "gamma": params["svc__gamma"],
            "cv_accuracy": round(float(self.search_.best_score_), 3),
            "test_accuracy": round(float(self.search_.score(self.X_test_, self.y_test_)), 3),
            "logistic_accuracy": round(float(logistic.score(self.X_test_, self.y_test_)), 3),
            "baseline_accuracy": round(float(baseline.score(self.X_test_, self.y_test_)), 3),
        }

    def noise(self):
        """The std of the 5 CV scores of the best setting (3 decimals) - how much the CV accuracy wobbles.

        Raises:
            RuntimeError: if fit() was not called
        """
        self.check_fitted()
        return round(float(self.search_.cv_results_["std_test_score"][self.search_.best_index_]), 3)

    def accuracy(self, C, gamma):
        """The mean CV accuracy (3 decimals) of one setting of the grid.

        Raises:
            RuntimeError: if fit() was not called
            ValueError: C or gamma is not in the grid
        """
        self.check_fitted()
        if C not in self.results_.index or gamma not in self.results_.columns:
            raise ValueError(f"(C={C!r}, gamma={gamma!r}) is not in the grid: "
                             f"C in {list(self.C_values)}, gamma in {list(self.gamma_values)}")
        return float(self.results_.loc[C, gamma])

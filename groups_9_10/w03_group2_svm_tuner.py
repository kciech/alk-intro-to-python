"""Group 2 (w03) - svm_tuner: tune a model for returning customers.

Authors: Yevhenii, Dzmitry, Jarosław
"""
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from ml_base import Analysis


class ReturnTuner(Analysis):
    """Use cross-validation to tune an SVM that predicts returning customers."""

    required_columns = ["returned"]

    def __init__(
        self,
        customers,
        features=("orders", "revenue", "recency_days", "tenure_days", "products"),
        C_values=(0.1, 1, 10, 100),
        gamma_values=(0.01, 0.1, 1, 10),
    ):
        """Set the feature columns and search grid. Raise ValueError for an unknown feature or the target."""
        super().__init__(customers)
        self.features = list(features)
        missing = [feature for feature in self.features if feature not in self.data.columns]
        if missing:
            raise ValueError(f"Unknown features: {missing}")
        if "returned" in self.features:
            raise ValueError("returned is the target and cannot be a feature.")
        self.C_values = list(C_values)
        self.gamma_values = list(gamma_values)

    def fit(self):
        """Tune on the training data and store the mean CV scores by C and gamma. Return self."""
        X = np.log1p(self.data[self.features])
        y = self.data["returned"]
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.25, random_state=0
        )

        search = GridSearchCV(
            make_pipeline(StandardScaler(), SVC()),
            {"svc__C": self.C_values, "svc__gamma": self.gamma_values},
            cv=5,
            return_train_score=True,
        ).fit(X_train, y_train)
        logistic = make_pipeline(StandardScaler(), LogisticRegression()).fit(X_train, y_train)
        baseline = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
        logistic_cv = cross_val_score(logistic, X_train, y_train, cv=5)
        svm_cv = np.array([
            search.cv_results_[f"split{fold}_test_score"][search.best_index_]
            for fold in range(search.n_splits_)
        ])

        cv = pd.DataFrame(search.cv_results_)
        results = cv.pivot_table(
            index="param_svc__C", columns="param_svc__gamma", values="mean_test_score"
        ).round(3)
        results.index.name = "C"
        results.columns.name = "gamma"
        self.best_ = {
            "C": search.best_params_["svc__C"],
            "gamma": search.best_params_["svc__gamma"],
            "cv_accuracy": search.best_score_,
            "test_accuracy": search.score(X_test, y_test),
            "logistic_accuracy": logistic.score(X_test, y_test),
            "baseline_accuracy": baseline.score(X_test, y_test),
        }
        self.cv_gains_ = svm_cv - logistic_cv
        self.search_ = search
        self.results_ = results
        return self

    def best(self):
        """Return the chosen C and gamma and the CV, test, logistic and baseline accuracies."""
        self.check_fitted()
        return self.best_.copy()

    def accuracy(self, C, gamma):
        """Return the CV accuracy for one grid setting. Raise ValueError if it was not tested."""
        self.check_fitted()
        if C not in self.results_.index or gamma not in self.results_.columns:
            raise ValueError(f"C={C}, gamma={gamma} was not tested.")
        return float(self.results_.loc[C, gamma])

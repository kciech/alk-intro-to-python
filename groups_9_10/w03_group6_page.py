# <div style="text-align: center"> Group project: Tuning & neural networks for our gift shop 🧠🛒 → on the class website 🌐

### <span style="color:red"> CLASS: w03 &nbsp;&nbsp; GROUP NUMBER: 6 &nbsp;&nbsp; CARD: 6 (data_hunger) &nbsp;&nbsp; MEMBERS: Jan Pyć, Maksym Tykhyi, Łukasz Sędzikowski </span>

**Before you start:** save a copy of this notebook as `w03_groupN_project.ipynb` (N = your group number). Keep it in today's folder
(next to `ml_base.py` and the folders `data/` and `groups_9_10/`).
## 🎯 The mission
The board of our gift shop has read about **neural networks** and asks two questions: *are they better than last week's models?* and
*can we make every model better by tuning its settings?* Six cards, one page each, on our **class website** - in the new section
*Classes 9+10*.

Like last week: **one class** that inherits from `Analysis` (in `ml_base.py`), works like scikit-learn (**create → `fit()` → use**),
and **one Streamlit page** that imports it. **Your presentation is your page.**
New on the page: `@st.cache_resource` (Part 3) - your model is trained **once**, not on every click.

### ⏱️ Timeline (55 min + presentations)
| Time | Step |
|---|---|
| 0-5 min | Read your card, split the roles (everybody codes! one *web person*, one *test person*) |
| 5-15 | **Step 1-3 - Spec**: the module with the class line, the method signatures + docstrings, and your tests - *before* any body |
| 15-32 | **Build**: AI writes bodies, tests decide. **Step 4**: answer your card's business question |
| 32-45 | **Step 5 - Your page**: fill in the template, test it with `preview()` |
| 45-50 | **Step 6 - Publish**: send your 2 files to GitHub (pull request) - into the folder **`groups_9_10/`** |
| 50-55 | Rehearse: everybody clicks through the page once and can explain `fit()` |
| then | 🎲 **Random group, random presenter - from the live website**: 3 min + 1 question about your code |
## ✅ Definition of done = how you are graded (0-2 points each, max 10)

| Criterion | 0 | 1 | 2 |
|---|---|---|---|
| **Works** | doesn't run | runs, but wrong/unchecked numbers | runs on the real data and the numbers make sense (you checked one by hand!) |
| **Tested & safe** | no tests | some asserts | ≥ 2 asserts per method **+** bad input raises a clear error (`ValueError`, or `RuntimeError` before `fit()`) |
| **Reusable** | code only in the notebook | `.py` module, weak docstrings | `.py` module with a class and docstrings good enough that another group could use it with `help()` |
| **Explained** | presenter can't explain | explains *what*, not *how* | presenter explains any line I point at + honest AI log + **one reason the number might not be real** |
| **Published** 🌐 | no page | page only on your laptop, or it crashes online | **live on the class website**: the 3 sections, at least **one widget that calls your class**, no error, first names only |

**Submission (today, 23:59, Blackboard):** `w03_groupN_project.ipynb` **+** `w03_groupN_<module>.py` **+** `w03_groupN_page.py` - one upload per group,
all full names in the notebook (on the **website**: first names only - it is public).
---
# ⚙️ Setup (run it, don't change it)
%load_ext autoreload
%autoreload 2

import sys
sys.path.insert(0, "groups_9_10")       # today's modules live in the folder groups_9_10/ - exactly like on the website

import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings("ignore", category=ConvergenceWarning)   # "the network stopped before it settled" - a warning, not an error

from ml_base import (load_digits_table, load_customers, load_titanic, load_daily, load_cars, titanic_split, time_split,
                     weekday_dummies, show_digit, PIXELS, WEEKDAYS, Analysis, expect_error, preview, stop_preview)

digits = load_digits_table()      # Cards 1, 6: one row per handwritten digit
customers = load_customers()      # Card 2:     one row per customer
titanic = load_titanic()          # Card 3:     one row per passenger
daily = load_daily()              # Card 4:     one row per day with sales
cars = load_cars()                # Card 5:     one row per car
print("digits", digits.shape, "| customers", customers.shape, "| titanic", titanic.shape,
      "| daily", daily.shape, "| cars", cars.shape)
### 📖 The five tables

| Table | One row = | Target | Important columns |
|---|---|---|---|
| **`digits`** (1,797) | one handwritten digit, 8 × 8 pixels | `digit` (0-9) | `p0` … `p63` = the pixels row by row, **0 (white) … 16 (black)**; the list of names: `PIXELS`. One row as a picture: `show_digit(digits.loc[i, PIXELS])` |
| **`customers`** (3,306) | a customer who bought Dec 2010 - Aug 2011 | `returned` (1 = bought again Sep - Dec 2011) | `orders`, `revenue`, `recency_days`, `tenure_days`, `products` - long tails → `np.log1p` |
| **`titanic`** (891) | a passenger | `survived` | `pclass`, `sex`, `age`, `sibsp`, `parch`, `fare`, `embarked` · **`titanic_split(titanic)`** → `X_train, X_test, y_train, y_test` with 8 numeric columns, ages filled (Part 1) |
| **`daily`** (305) | a day with sales | `revenue` (GBP) | `weekday`, `day_number` (trend), `temp_mean`, `rain_mm`, ... · `time_split(daily)` → train (to Sep 2011), test (Oct - Dec) · `weekday_dummies()` |
| **`cars`** (201) | a car from 1985 | `price` (USD) | `horsepower` (2 missing), `engine-size`, `curb-weight`, `city-mpg`, `width` - already cleaned (`"?"` → NaN) |

### 🧬 Your class inherits from `Analysis` (the same as last week)
| You get | What it does |
|---|---|
| `MyClass(data)` | checks `data` is a DataFrame (`TypeError`) with the `required_columns` (`ValueError`), stores a **copy** in `self.data`, sets `self.results_ = None` |
| `self.check_fitted()` | raises `RuntimeError` if `fit()` hasn't been called - call it at the start of every method except `fit()` |
| `print(obj)` | `MyClass(305 rows, fitted)` |

All cards have **extra arguments** → write your own `__init__` and call `super().__init__(data)` **first**.

### ⚠️ Three things from Parts 1-2 you will need
- `MLPClassifier(hidden_layer_sizes=(64,), ...)` / `MLPRegressor(hidden_layer_sizes=(32,), ...)` - always write **`hidden_layer_sizes=`**
  (in new scikit-learn the first positional argument of `MLPRegressor` is something else!).
- Networks want **small inputs**: pixels `/ 16`, other columns `StandardScaler` (inside a `make_pipeline`).
- Choose settings on **training / validation** data (or cross-validation) - the **test** part is opened once.
help(Analysis)
---
# 🃏 The cards
Class names, method names and arguments are **requirements**. Your file names: **`groups_9_10/w03_groupN_<module>.py`** and
**`groups_9_10/w03_groupN_page.py`** (e.g. group 2 → `groups_9_10/w03_group2_svm_tuner.py` + `groups_9_10/w03_group2_page.py`).
The website finds your page by this name.
## Card 1 - `digit_reader` - can a network read handwritten order numbers? ✍️
Works on `digits`. Our shop gets order forms by post; every order number has **6 digits**.

| Method | Does / returns |
|---|---|
| `DigitReader(digits, hidden=(64,), alpha=0.0001)` | `required_columns = ["digit"]`; `hidden` must be a **tuple** of positive ints (e.g. `(64,)`, `(32, 16)`), otherwise `ValueError` |
| `.fit()` | `X` = the `PIXELS` columns, `y` = `digit`; `train_test_split(..., test_size=0.25, random_state=0, stratify=y)`; keep the test part in `self.X_test_` (pixels 0-16) and `self.y_test_`; `MLPClassifier(hidden_layer_sizes=hidden, alpha=alpha, max_iter=500, random_state=0)` trained on the pixels **/ 16**; `self.results_` = **dict** `{"accuracy", "baseline_accuracy", "n_train", "n_test"}` (test part; baseline = `DummyClassifier`); returns `self` |
| `.predict(image)` | the digit (**int**) for ONE image - an 8×8 array or 64 values, 0-16; not 64 values or outside 0-16 → `ValueError` (Task 4!) |
| `.probabilities(image)` | **Series**, index 0-9: the probability of each digit (3 decimals) |
| `.confusion()` | **DataFrame** 10×10 on the test images: rows `real 0` … `real 9`, columns `read 0` … `read 9` |

**Business question:** How often will a whole **6-digit** order number be read right? Which digits get confused? How much does a bigger or
smaller network change it? What happens on **dirty scans** (add noise: `np.clip(image + rng.normal(0, 4, 64), 0, 16)`)?
**Your page must have:** accuracy next to the baseline · a test-image slider (+ noise slider) → the image, what the network reads, the probabilities.

*Useful:* `from sklearn.neural_network import MLPClassifier`; `from sklearn.dummy import DummyClassifier`;
`pd.DataFrame(values.reshape(1, 64) / 16, columns=PIXELS)` = one image as a one-row table with the training column names;
`from sklearn.metrics import confusion_matrix`; on a page: `st.pyplot(show_digit(image).figure)`, `st.bar_chart(series)`
## Card 2 - `svm_tuner` - can tuning make last week's return model better? 🎛️
Works on `customers`. Target: `returned`. Last week's logistic regression reached ~68% (baseline 59%). Does a **tuned SVM** do better?

| Method | Does / returns |
|---|---|
| `ReturnTuner(customers, features=("orders", "revenue", "recency_days", "tenure_days", "products"), C_values=(0.1, 1, 10, 100), gamma_values=(0.01, 0.1, 1, 10))` | `required_columns = ["returned"]`; a feature that is not a column → `ValueError` |
| `.fit()` | `X = np.log1p(features)`; `train_test_split(..., test_size=0.25, random_state=0)`; `GridSearchCV(make_pipeline(StandardScaler(), SVC()), {"svc__C": ..., "svc__gamma": ...}, cv=5)` on the **training** part (keep it in `self.search_`); `self.results_` = **DataFrame** of the mean CV accuracies, index `C`, columns `gamma` (3 decimals); returns `self` |
| `.best()` | **dict** `{"C", "gamma", "cv_accuracy", "test_accuracy", "logistic_accuracy", "baseline_accuracy"}` - the winner's test accuracy (the test part used **once**), next to a scaled `LogisticRegression` and the baseline on the same test part |
| `.accuracy(C, gamma)` | the CV accuracy of one setting; a setting that is not in the grid → `ValueError` |

**Business question:** How much did tuning buy compared with the logistic regression - and is that more than the noise? Which settings overfit?
**Your page must have:** the tuned SVM next to the logistic regression and the baseline · the grid table · two selectors (C, gamma) → CV accuracy.
⏱️ `fit()` takes ~10 s (80 SVMs) - fine in the notebook, **the cache on the page is a must**.

*Useful:* `pd.DataFrame(search.cv_results_).pivot_table(index="param_svc__C", columns="param_svc__gamma", values="mean_test_score")`;
`search.best_params_`, `search.best_score_`, `search.score(X_test, y_test)`; `st.select_slider(label, options, value)`
## Card 3 - `early_stop` - how long should a neural network learn? ⏱️
Works on `titanic`. A network learns epoch by epoch. Too short = it hasn't learned; too long = it **memorises** the training passengers.

| Method | Does / returns |
|---|---|
| `TrainingCurve(titanic, hidden=(256, 256), epochs=300)` | `required_columns = ["survived", "pclass", "sex", "age", "sibsp", "parch", "fare", "embarked"]`; `epochs` not an int ≥ 1 → `ValueError` |
| `.fit()` | `titanic_split(self.data)` → rest + **test**; the rest split again `train_test_split(..., test_size=0.25, random_state=0)` → train + **validation**; `StandardScaler` fitted on train; `MLPClassifier(hidden_layer_sizes=hidden, random_state=0)`; for every epoch: `net.partial_fit(X_train, y_train, classes=[0, 1])` (= one more epoch), then record train and validation accuracy (and the test accuracy in a separate `self.test_scores_` - **not** used for choosing); `self.results_` = **DataFrame** index `epoch` (1, 2, …), columns `train_accuracy`, `val_accuracy` (3 decimals); returns `self` |
| `.best_epoch()` | the (first) epoch with the highest validation accuracy (int) |
| `.report()` | **dict** `{"best_epoch", "val_accuracy", "test_at_best", "test_at_end", "train_at_end"}` |
| `.plot()` | train + validation accuracy per epoch, dashed line at the best epoch; returns the `Axes` |

**Business question:** After how many epochs should we stop? What happens to train and validation accuracy after that? Does the **test** part
agree with the validation part - and why might it not (how many passengers are in the validation part)? Try a small network `hidden=(16,)`.
**Your page must have:** the learning curve · best epoch + test accuracy there · a slider "stop after N epochs" → train / validation accuracy and the gap.

*Useful:* `net.partial_fit(...)` continues training where it stopped (`fit` would start again); `self.results_.plot(ax=ax)`;
`ax.axvline(x, linestyle="--")`; `idxmax()`; scikit-learn can stop by itself: `MLPClassifier(early_stopping=True)`
## Card 4 - `nn_forecast` - does a neural network forecast sales better? 📈
Works on `daily`: `train, test = time_split(daily)` (train = Dec 2010 - Sep 2011, test = Oct - Dec 2011). Last week's best linear model: MAE £12,554.

| Method | Does / returns |
|---|---|
| `NetForecaster(train, extra=("day_number",), hidden=(32,), scale_target=True, seed=0)` | `required_columns = ["revenue", "weekday"]`; an `extra` column that is not in the table → `ValueError` |
| `.fit()` | `X` = `weekday_dummies(self.data)` + the `extra` columns; the network = `make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=hidden, max_iter=5000, random_state=seed))`; if `scale_target`: wrap it in `TransformedTargetRegressor(regressor=..., transformer=StandardScaler())` (revenue ~30,000 → mean 0, std 1); also fit a `LinearRegression` on the same `X`; `self.results_` = **dict** `{"train_mae_net", "train_mae_linear"}` (whole GBP); returns `self` |
| `.predict(days)` | **NumPy array**: the network's forecast for a table of days (`weekday` + the `extra` columns) - also for **one** day |
| `.score(test)` | **dict** `{"net", "linear", "baseline"}`: test MAE in whole GBP (baseline = the training mean) |
| `.seed_spread(test, seeds=range(5))` | **Series** index seed: the network's test MAE for each random seed (same data, same settings) |

**Business question:** Is the network better than the linear regression - with `extra=()`, `("day_number",)`, `("day_number", "temp_mean", "rain_mm")`?
What happens with `scale_target=False` - and why? How much does the result move with the **seed** alone?
**Your page must have:** the three MAEs · feature selector + "scale" checkbox · the seed spread · a one-day input → forecast.

*Useful:* `from sklearn.neural_network import MLPRegressor`; `from sklearn.compose import TransformedTargetRegressor`;
`pd.concat([weekday_dummies(df), df[self.extra]], axis=1)`; MAE = `np.mean(np.abs(actual - predicted))`
## Card 5 - `model_arena` - which model prices cars best - fairly compared? 🏁
Works on `cars`. Four models, the **same** folds, one honest table.

| Method | Does / returns |
|---|---|
| `ModelArena(cars, features=("horsepower", "engine-size", "curb-weight", "city-mpg", "width"), folds=5)` | `required_columns = ["price"]`; an unknown feature → `ValueError`; `folds` not an int ≥ 2 → `ValueError` |
| `.fit()` | drop cars with missing features/price; `KFold(folds, shuffle=True, random_state=0)`; `cross_val_score(model, X, y, cv=folds, scoring="neg_mean_absolute_error")` (minus → MAE) for: `"baseline"` `DummyRegressor()`, `"linear"` `LinearRegression()`, `"knn"` `make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=5))`, `"neural_net"` `TransformedTargetRegressor(regressor=make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(32,), max_iter=5000, random_state=0)), transformer=StandardScaler())`; `self.results_` = **DataFrame** index model, columns `mean_mae`, `std_mae` (whole USD), **best first**; returns `self` |
| `.winner()` | the name of the model with the lowest mean MAE |
| `.clear_winner()` | `True` if the second model's mean MAE is higher than the winner's by **more than the winner's std** |
| `.predict(model_name, **car)` | the price (whole USD) of ONE car from that model, trained on all cars; unknown model or a missing feature → `ValueError` |
| `.plot()` | bars of `mean_mae` with `std_mae` as error bars; returns the `Axes` |

**Business question:** Which model should the board use? Is the win **clear**, or within the noise of the folds? Try 3 and 10 folds.
What happens to the neural network **without** `TransformedTargetRegressor` (prices in the thousands)?
**Your page must have:** the results table + plot · winner + "clear?" · car sliders + model selector → price.

*Useful:* `from sklearn.model_selection import KFold, cross_val_score`; `from sklearn.neighbors import KNeighborsRegressor`;
`from sklearn.dummy import DummyRegressor`; `pd.DataFrame([car])[self.features]` = one car as a one-row table; `ax.bar(x, y, yerr=std, capsize=6)`
## Card 6 - `data_hunger` - more data or a bigger network? 📚
Works on `digits`. Collecting handwriting samples costs money. Would a **bigger network** do the same job?

| Method | Does / returns |
|---|---|
| `DataHunger(digits, sizes=(25, 50, 100, 200, 400, 800, 1347), hidden=(64,))` | `required_columns = ["digit"]`; a size < 10 or > 1347 (the training part) → `ValueError` |
| `.fit()` | pixels **/ 16**; `train_test_split(..., test_size=0.25, random_state=0, stratify=y)`; for every size `n`: `MLPClassifier(hidden_layer_sizes=hidden, max_iter=1000, random_state=0)` trained on the **first n** training images, tested on **all** test images; `self.results_` = **DataFrame** index `n_train`, columns `train_accuracy`, `test_accuracy` (3 decimals); returns `self` |
| `.images_needed(target=0.95)` | the smallest `n_train` with test accuracy ≥ target, or `None` |
| `.bigger_network(n_train, hidden=(256, 256))` | the test accuracy of a **bigger** network trained on the first `n_train` images; `n_train` outside 10 … 1347 → `ValueError` |
| `.plot()` | the learning curve: train and test accuracy over `n_train` (log x axis); returns the `Axes` |

**Business question:** How many handwriting samples do we need for 90% / 95%? With 100 images: does a 4× bigger network help as much as more data?
Why is the **train** accuracy useless here?
**Your page must have:** the learning curve · images needed · a size selector → our network vs the bigger network.

*Useful:* `self.X_train_[:n]` = the first n rows; `self.results_.plot(ax=ax, marker="o", logx=True)`; on the page cache `bigger_network`
with `@st.cache_data` (it trains a network on every call)
---
# 🛠️ Work area

## Step 1 - Spec: your module (class, signatures, docstrings)
Change the file name in the first line (`groups_9_10/w03_groupN_<module>.py`), write the class line, `required_columns`, `__init__` and all
method signatures + docstrings, bodies `...`. Run the cell to save the file. Then (Step 3) your tests. **Only then** the bodies - with
Copilot - and re-run this cell after every change.
%%writefile groups_9_10/w03_group6_data_hunger.py
"""Group 6 (w03) - data_hunger: how many handwriting samples does a neural network need - and does a bigger network help instead?

Authors: Jan, Maksym, Łukasz
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

from ml_base import Analysis, PIXELS

MIN_SIZE = 10        # fewer images than this cannot even contain every digit once
MAX_SIZE = 1347      # the training part: 75% of 1,797 images


def _check_hidden(hidden):
    """Raise ValueError unless `hidden` is a non-empty tuple of positive ints, e.g. (64,) or (256, 256)."""
    if (not isinstance(hidden, tuple) or len(hidden) == 0
            or not all(isinstance(h, (int, np.integer)) and not isinstance(h, bool) and h > 0 for h in hidden)):
        raise ValueError(f"hidden must be a tuple of positive ints, e.g. (64,) - got {hidden!r}")


def _check_size(n):
    """Raise ValueError unless `n` is an int between MIN_SIZE and MAX_SIZE."""
    if not isinstance(n, (int, np.integer)) or isinstance(n, bool) or not MIN_SIZE <= n <= MAX_SIZE:
        raise ValueError(f"a training size must be an int between {MIN_SIZE} and {MAX_SIZE} - got {n!r}")


class DataHunger(Analysis):
    """Learning curve of a neural network on handwritten digits: test accuracy for growing amounts of training images.

    Every size n trains a fresh MLPClassifier on the FIRST n training images and tests it on ALL 450 test images
    (the same test images for every n, so the numbers are comparable).

    Usage:
        hunger = DataHunger(digits, sizes=(25, 100, 400), hidden=(64,)).fit()
        hunger.results_                        # DataFrame: n_train -> train_accuracy, test_accuracy
        hunger.images_needed(0.95)             # smallest n_train with test accuracy >= 95% (or None)
        hunger.bigger_network(100)             # test accuracy of a (256, 256) network on 100 images
        hunger.plot()                          # the learning curve (log x axis)

    Args:
        data:   the digits table (load_digits_table()) - needs the column `digit` and the pixels p0 ... p63
        sizes:  the training sizes to try, each an int from 10 to 1347
        hidden: the hidden layers of OUR network, a tuple of positive ints

    Raises:
        TypeError:  data is not a DataFrame
        ValueError: `digit` column missing, a size outside 10 ... 1347, or a bad `hidden`
    """
    required_columns = ["digit"]

    def __init__(self, data, sizes=(25, 50, 100, 200, 400, 800, 1347), hidden=(64,)):
        super().__init__(data)                         # FIRST: the checks of Analysis + self.data + self.results_ = None
        missing = [p for p in PIXELS if p not in self.data.columns]
        if missing:
            raise ValueError(f"data is missing {len(missing)} pixel columns, e.g. {missing[:3]}")
        sizes = tuple(sizes)
        if len(sizes) == 0:
            raise ValueError("sizes must contain at least one training size")
        for n in sizes:
            _check_size(n)
        _check_hidden(hidden)
        self.sizes = tuple(sorted(set(int(n) for n in sizes)))
        self.hidden = hidden

    def fit(self):
        """Train one network per size and store the learning curve.

        Pixels are divided by 16 (0-16 -> 0-1); train_test_split(test_size=0.25, random_state=0, stratify=digit).
        For every n in `sizes`: MLPClassifier(hidden_layer_sizes=hidden, max_iter=1000, random_state=0) on the
        first n training images, scored on those n images (train) and on all test images (test).

        Stores:
            self.X_train_, self.X_test_, self.y_train_, self.y_test_ - the split (pixels already / 16)
            self.results_ - DataFrame, index `n_train`, columns `train_accuracy`, `test_accuracy` (3 decimals)

        Returns:
            self
        """
        X = self.data[PIXELS].to_numpy(dtype=float) / 16
        y = self.data["digit"].to_numpy()
        self.X_train_, self.X_test_, self.y_train_, self.y_test_ = train_test_split(
            X, y, test_size=0.25, random_state=0, stratify=y)
        rows = []
        for n in self.sizes:
            if n > len(self.X_train_):
                raise ValueError(f"size {n} is larger than the training part ({len(self.X_train_)} images)")
            net = self._train(n, self.hidden)
            rows.append({"n_train": n,
                         "train_accuracy": net.score(self.X_train_[:n], self.y_train_[:n]),
                         "test_accuracy": net.score(self.X_test_, self.y_test_)})
        self.results_ = pd.DataFrame(rows).set_index("n_train").round(3)
        return self

    def _train(self, n, hidden):
        """A fresh MLPClassifier with these hidden layers, trained on the first n training images."""
        net = MLPClassifier(hidden_layer_sizes=hidden, max_iter=1000, random_state=0)
        return net.fit(self.X_train_[:n], self.y_train_[:n])

    def images_needed(self, target=0.95):
        """The smallest n_train (of the sizes tried) whose TEST accuracy is >= target, or None if no size reaches it.

        Args:
            target: the accuracy to reach, a number between 0 and 1 (e.g. 0.9 = 90%)

        Raises:
            RuntimeError: if fit() was not called
            ValueError:   target not between 0 and 1
        """
        self.check_fitted()
        if isinstance(target, bool) or not isinstance(target, (int, float)) or not 0 <= target <= 1:
            raise ValueError(f"target must be a number between 0 and 1 (e.g. 0.95) - got {target!r}")
        enough = self.results_.index[self.results_["test_accuracy"] >= target]
        return int(enough.min()) if len(enough) else None

    def bigger_network(self, n_train, hidden=(256, 256)):
        """Test accuracy (3 decimals) of a BIGGER network trained on the first n_train training images.

        Same data, same split, same settings as fit() - only the hidden layers differ. Trains a network on every
        call (a few seconds) - on a page, cache it.

        Args:
            n_train: how many training images, an int from 10 to 1347
            hidden:  the hidden layers of the bigger network, default (256, 256)

        Raises:
            RuntimeError: if fit() was not called
            ValueError:   n_train outside 10 ... 1347, or a bad `hidden`
        """
        self.check_fitted()
        _check_size(n_train)
        _check_hidden(hidden)
        net = self._train(int(n_train), hidden)
        return round(float(net.score(self.X_test_, self.y_test_)), 3)

    def plot(self, ax=None):
        """The learning curve: train and test accuracy over n_train (log x axis). Returns the matplotlib Axes.

        Raises:
            RuntimeError: if fit() was not called
        """
        self.check_fitted()
        if ax is None:
            _, ax = plt.subplots(figsize=(7, 4))
        self.results_.plot(ax=ax, marker="o", logx=True)
        ax.set_xticks(self.results_.index)
        ax.set_xticklabels(self.results_.index)
        ax.minorticks_off()
        ax.set_xlabel("training images (log scale)")
        ax.set_ylabel("accuracy")
        ax.set_title(f"How much data does a {self.hidden} network need?")
        ax.grid(alpha=0.3)
        return ax

## Step 2 - Import and try it
import w03_group6_data_hunger as gm

help(gm.DataHunger)
# try the class on the real data (small: 3 sizes)
try_it = gm.DataHunger(digits, sizes=(25, 100, 400)).fit()
print(try_it)
try_it.results_
## Step 3 - Tests
At least **2 asserts per method** + checks that bad input / a missing `fit()` raise errors. Some ideas:
```python
model = gm.MyAnalysis(digits)
assert expect_error(model.my_method, error=RuntimeError)     # not fitted yet
assert expect_error(gm.MyAnalysis, digits, setting=0)        # bad argument -> ValueError
assert model.fit() is model                                  # fit() returns self
assert isinstance(model.results_, dict)                      # the right type
assert expect_error(gm.MyAnalysis, "not a table", error=TypeError)   # comes from Analysis
```
**Check one number by hand** (e.g. the baseline, the number of test rows). **Train vs test:** is the number you report on data the model has
**not** seen? For a page, also test the **one-row case**: one image, one day, one car.
Networks are slow-ish: test with **small** settings (`epochs=20`, few `sizes`) - and run the full version once for Step 4.
# tests - small settings first (fast), the full version runs in Step 4
small = gm.DataHunger(digits, sizes=(25, 100))

# --- __init__: bad input -> clear errors
assert expect_error(gm.DataHunger, "not a table", error=TypeError)           # from Analysis
assert expect_error(gm.DataHunger, digits.drop(columns="digit"))             # missing target column
assert expect_error(gm.DataHunger, digits, sizes=(5, 100))                   # size < 10
assert expect_error(gm.DataHunger, digits, sizes=(100, 2000))                # size > 1347 (the training part)
assert expect_error(gm.DataHunger, digits, sizes=())                         # no sizes at all
assert expect_error(gm.DataHunger, digits, hidden=64)                        # hidden must be a TUPLE
assert expect_error(gm.DataHunger, digits, hidden=(64, 0))                   # ... of positive ints
assert small.sizes == (25, 100) and small.hidden == (64,)

# --- every method before fit() -> RuntimeError
assert expect_error(small.images_needed, error=RuntimeError)
assert expect_error(small.bigger_network, 100, error=RuntimeError)
assert expect_error(small.plot, error=RuntimeError)

# --- fit()
assert small.fit() is small                                                  # returns self
assert isinstance(small.results_, pd.DataFrame)
assert list(small.results_.index) == [25, 100] and small.results_.index.name == "n_train"
assert list(small.results_.columns) == ["train_accuracy", "test_accuracy"]
assert small.results_.isin(np.arange(0, 1.001, 0.001).round(3)).all().all()  # 3 decimals, between 0 and 1
# check by hand: 1,797 images, 25% test -> 450 test, 1,347 train; pixels / 16 -> max 1.0
assert len(small.X_test_) == 450 and len(small.X_train_) == 1347
assert small.X_train_.max() == 1.0 and small.X_train_.min() == 0.0
assert small.results_.loc[100, "test_accuracy"] > small.results_.loc[25, "test_accuracy"]   # more data -> better
assert small.results_.loc[100, "test_accuracy"] > 0.102                                     # beats the baseline (most frequent digit)

# --- images_needed()
assert small.images_needed(0.5) == 25                                        # the smallest size that reaches it
assert small.images_needed(0.999) is None                                    # nobody reaches 99.9%
assert expect_error(small.images_needed, 95)                                 # 95 is not between 0 and 1
assert expect_error(small.images_needed, "0.95")

# --- bigger_network()
big = small.bigger_network(25)
assert isinstance(big, float) and 0 <= big <= 1
assert small.bigger_network(25) == big                                       # random_state=0 -> same answer every time
assert expect_error(small.bigger_network, 9)                                 # outside 10 ... 1347
assert expect_error(small.bigger_network, 1348)
assert expect_error(small.bigger_network, 100, hidden=[256])                 # a list, not a tuple

# --- plot()
ax = small.plot()
assert ax.get_xscale() == "log"
assert len(ax.get_lines()) == 2                                              # train + test
plt.close("all")

# --- the one-row case the page uses: selecting ONE size from results_
assert 0 < small.results_.loc[25, "test_accuracy"] <= 1
assert str(small).endswith("fitted)")

print("All tests passed ✅")

## Step 4 - Answer the business question (use YOUR class)
# business question - the FULL version (7 sizes x 1 network ≈ 3 s, plus 7 bigger networks ≈ 10 s)
hunger = gm.DataHunger(digits).fit()
display(hunger.results_)

print("Images needed for 90%:", hunger.images_needed(0.90), "| for 95%:", hunger.images_needed(0.95))

compare = pd.DataFrame({
    "our (64,)": hunger.results_["test_accuracy"],
    "bigger (256, 256)": [hunger.bigger_network(n) for n in hunger.results_.index],
})
compare["gain"] = (compare["bigger (256, 256)"] - compare["our (64,)"]).round(3)
display(compare)

# with 100 images: a bigger network or 4x more data?
print("100 images, our network:      ", hunger.results_.loc[100, "test_accuracy"])
print("100 images, (256,) = 4x wider:", hunger.bigger_network(100, hidden=(256,)))
print("100 images, (256, 256):       ", compare.loc[100, "bigger (256, 256)"])
print("400 images (4x data), ours:   ", hunger.results_.loc[400, "test_accuracy"])

# why are the small sizes shaky? which digits are in the first 25 training images?
print("Digits 0-9 in the first 25 training images:", np.bincount(hunger.y_train_[:25], minlength=10))

hunger.plot();

### Our answer
- **90% needs ~100 images, 95% needs ~800 images** (of the sizes we tried: 25, 50, 100, 200, 400, 800, 1347). Above 800 the curve is flat (97.1% → 97.3%).
- **With 100 images, more data beats a bigger network:** our (64,) network reads 90.4%; a 4× wider network `(256,)` also 90.4%,
  the huge `(256, 256)` network 91.6% (+1.2 points). **4× more data** (400 images) gives 94.7% (+4.3 points). → spend the money on samples, not on a bigger network.
- **Why train accuracy is useless:** it is 100% for *every* size - even with 25 images the network simply memorises them. Only the
  450 unseen test images tell us how well it reads new handwriting.
- **Why the number might not be real:** 450 test images → one image = 0.2 points, so gains of ~1 point are noise; the *first* 25
  training images contain **no 1 and no 8**, so the small sizes depend on luck of the shuffle; one seed; and all images come from
  only 13 writers.

## Step 5 - Your page 🌐
Fill in the template: change the **two import lines** and the `<...>` gaps, add your widget(s). Rules:
- the **first line** of the docstring = the name of your page in the menu, e.g. `Group 2 - Can tuning make our return model better?`
- the page **uses your class** - no copy-pasted model code on the page
- **`@st.cache_resource`**: the function that creates + fits your model runs **once** (per argument value) - otherwise every click retrains
- **first names only** (the site is public); one-row inputs with **the same columns** your class expects

Test it: run the cell, then `preview()` - the whole site opens; your page is under *Classes 9+10 · w03*.
After every change: re-run the cell → in the browser **Rerun** (or `R`). A red box on the page = read the last line of the error.
%%writefile groups_9_10/w03_group6_page.py
"""Group 6 - More handwriting samples or a bigger network?"""
import pandas as pd
import streamlit as st

from ml_base import load_digits_table
from w03_group6_data_hunger import DataHunger

SIZES = (25, 50, 100, 200, 400, 800, 1347)

st.title("📚 More handwriting samples or a bigger network?")
st.caption("Card 6 · Team: Jan, Maksym, Łukasz")


@st.cache_resource                                   # the 7 networks of the learning curve are trained ONCE
def get_model():
    return DataHunger(load_digits_table(), sizes=SIZES, hidden=(64,)).fit()


@st.cache_data                                       # bigger_network() trains a network on every call -> remember each answer
def bigger_accuracy(n_train):
    return get_model().bigger_network(n_train, hidden=(256, 256))


model = get_model()
results = model.results_
need_90, need_95 = model.images_needed(0.90), model.images_needed(0.95)

st.header("1️⃣ What we built")
st.markdown(f"""
`DataHunger(digits, sizes, hidden=(64,))` - trains a neural network (`MLPClassifier`, 64 hidden neurons) on the **first n**
training images for every n in `{SIZES}` and tests each one on the **same {len(model.X_test_)} test images** it never saw.
`.fit()` → the learning curve · `.images_needed(target)` → smallest n that reaches the target ·
`.bigger_network(n)` → the test accuracy of a much bigger network `(256, 256)` on the same n images · `.plot()` → the chart.
""")

st.header("2️⃣ Our answer to the board")
col1, col2, col3 = st.columns(3)
col1.metric("Images needed for 90% (test)", need_90 if need_90 else "not reached")
col2.metric("Images needed for 95% (test)", need_95 if need_95 else "not reached")
col3.metric("Baseline: always one digit", "10.2%")
st.pyplot(model.plot().figure)
st.dataframe(results.style.format("{:.1%}"))
st.markdown(f"""
**Collect data, don't buy a bigger network.** With 100 images our network reads {results.loc[100, 'test_accuracy']:.1%};
a ~100× bigger network on the same 100 images only reaches {bigger_accuracy(100):.1%}, but **4× more data** (400 images)
gives {results.loc[400, 'test_accuracy']:.1%}. About **100 samples** are enough for 90%, about **800** for 95%.
The **train** accuracy is 100% for every size - the network memorises its training images, so it tells us nothing.
""")

st.header("🎛️ Try it yourself")
n = st.select_slider("Number of training images", options=SIZES, value=100)
ours = results.loc[n, "test_accuracy"]
with st.spinner("Training the bigger network (first time for this size only)..."):
    big = bigger_accuracy(n)
left, right = st.columns(2)
left.metric("Our network (64,)", f"{ours:.1%}")
right.metric("Bigger network (256, 256)", f"{big:.1%}", f"{(big - ours) * 100:+.1f} points")
st.bar_chart(pd.Series({"our network (64,)": ours, "bigger (256, 256)": big}, name="test accuracy"))

st.header("3️⃣ Is our number real? + what the AI got wrong")
st.markdown("""
- **Only 450 test images**: one image = 0.2 points, so a difference of 1 point (e.g. 94.4% vs 94.7%) is within the noise.
- **"The first n images" is one random draw**: the first 25 training images contain **no 1 and no 8** at all - the network
  cannot read a digit it has never seen. Another shuffle would give a different curve for small n.
- One seed (`random_state=0`) and all 1,797 images come from only **13 writers** - our customers' handwriting may need more samples.
- **AI:** the AI (Claude Code) wrote the code; we checked the numbers by hand (450 test / 1,347 train images, baseline 10.2%).
  Misleading: the "bigger network" `(256, 256)` is not 4× bigger, it has ~100× more weights. A real 4× wider network `(256,)`
  on 100 images gives exactly the same 90.4% as ours.
""")

preview()                 # the whole class website: open "Classes 9+10 · w03" in the menu -> your page
stop_preview()
## Step 6 - Publish 🚀 (one person, ~5 min)
Into the folder **`groups_9_10`**. You need a **GitHub account** (free: https://github.com/signup) - one per group is enough.
The class repository address is on the board / on the Home page of the site.

⚠️ **Fork FIRST, then create the files in YOUR fork.** (The shortcut *Add file → Create new file* directly in the class repository →
*Fork this repository* has a known GitHub bug - the fork fails every time. Don't use it.)

**A. Your own copy (fork) - once:**
- **No fork yet:** open the class repository → button **Fork** (top right) → **Create fork**.
- **Fork from last week:** open *your* fork (`github.com/<your-name>/alk-intro-to-python`) → **Sync fork → Update branch** - otherwise
  the folder `groups_9_10` is missing there.

Check the address bar: from now on you are in **`github.com/<your-name>/...`**, not in `kciech/...`.

**B. Your two files - in YOUR fork** (first the module, then the page):
1. Click the folder **`groups_9_10`** (not `groups`!) → **Add file → Create new file**.
2. File name: exactly `w03_groupN_<module>.py` for the module, `w03_groupN_page.py` for the page - with **today's** group number N
   (you are already inside `groups_9_10/`; a wrong name = your page is not in the menu). Open your file in VS Code → `Ctrl+A`, `Ctrl+C` →
   paste it into GitHub.
3. **Commit changes…** → *Commit directly to the `main` branch* → **Commit changes**. Then the second file the same way.

**C. ONE pull request with both files:**
1. On the main page of your fork: **Contribute → Open pull request**. Check: *base repository* = `kciech/alk-intro-to-python`, and
   **Files changed** shows your 2 files in `groups_9_10/`.
2. Title: `w03 group N (9+10)` → **Create pull request**.
3. Tell the instructor "pull request sent". After the **merge** the page appears on the live site within ~1-2 minutes, in the menu
   *Classes 9+10 · w03*. The first visit trains your model (cache!) - wait a few seconds.

**Something wrong?** Edit the file in *your fork* (✏️) → paste the new version → *Commit changes*. Not merged yet → the open pull request
updates by itself. Already merged → **Contribute → Open pull request** again. ***No GitHub at all?*** Send the two files to the
instructor (Blackboard) - Plan B.
## Step 7 - Peer check (if you have 3 minutes) 🔄
Open the page of the next group (group 1 → 2, …, last → 1). Use **only the page**. Then write below and tell them:
- Did I understand the question and the answer without asking? ____
- Did the widget work? Was it fast after the first click? ____
- One suggestion: ____
---
## 🤖 AI log (required - this is your disclosure)
| # | Tool | Prompt (what we asked) | What was wrong / what we changed |
|---|---|---|---|
| 1 | Claude Code | "Write the class `DataHunger(Analysis)` from Card 6 in `groups_9_10/w03_group6_data_hunger.py`: signatures + docstrings only, bodies `...`" | Docstrings OK; we added that sizes are sorted and duplicates removed, and that `hidden` must be a **tuple** |
| 2 | Claude Code | "Write tests for DataHunger: ≥ 2 asserts per method, `expect_error` for bad sizes (< 10, > 1347), bad `hidden`, and `RuntimeError` before `fit()`" | Checked by hand: 1,797 images → 450 test / 1,347 train, pixels 0-1 after `/ 16`, baseline 10.2% |
| 3 | Claude Code | "Fill in the bodies of `fit()`, `images_needed()`, `bigger_network()` and `plot()` so that our tests pass" | `bigger_network()` trains a new network on every call (~4 s for 1,347 images) → on the page it needs `@st.cache_data` |
| 4 | Claude Code | "With 100 images: does a 4× bigger network help as much as 4× more data?" | The card's "bigger network" `(256, 256)` is really ~100× more weights, not 4× → we added a true 4× wider `(256,)`: same 90.4% as ours |
| 5 | Claude Code | "Why is the test accuracy with 25 images so low (68.7%)?" | The first 25 training images contain **no 1 and no 8** (`np.bincount`) → the small sizes depend on the shuffle; we report it as a limit |
| 6 | Claude Code | "Fill in the page template for Card 6: learning curve, images needed, a size selector → our network vs the bigger one, cache the model" | Train accuracy is 100% for every size (the network memorises) → the page shows only **test** accuracy; first click per size is slow (spinner), then cached |

## 👥 Who did what
| Name (full name - this notebook is NOT public) | Contribution (module / tests / page / publishing / presentation) |
|---|---|
| Jan Pyć | module (`DataHunger` class, `fit()`, `images_needed()`) · publishing (fork + pull request) |
| Maksym Tykhyi | tests (Step 3, checked the 450 / 1,347 split and the baseline by hand) · `bigger_network()` + `plot()` · business question (Step 4) |
| Łukasz Sędzikowski | web person: the page (`w03_group6_page.py`, cache, slider) · AI log · presentation |

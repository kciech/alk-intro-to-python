"""Group 2 - Can tuning make our return model better?"""
import streamlit as st

from ml_base import load_customers
from w01_group2_svm_tuner import ReturnTuner          # <- OUR module and OUR class

st.title("🎛️ Can tuning make our return model better?")
st.caption("Card 2 · Team: Ege, Maksym, Antek")


@st.cache_resource                                     # 80 SVMs (~10 s) are trained ONCE - not on every click
def get_tuner():
    return ReturnTuner(load_customers()).fit()


with st.spinner("Tuning 16 settings x 5 folds = 80 SVMs (only the first visit)..."):
    tuner = get_tuner()
best = tuner.best()

st.header("1️⃣ What we built")
st.markdown(f"""
`ReturnTuner(customers, features, C_values, gamma_values)` - predicts if a customer **comes back** (Sep - Dec 2011)
from `orders`, `revenue`, `recency_days`, `tenure_days`, `products` (log1p, then scaled).
`.fit()` → tries every **C × gamma** of an SVM with 5-fold cross-validation on the **training** customers ·
`.best()` → the winner on the **{len(tuner.X_test_)} test customers**, next to a logistic regression and the baseline ·
`.accuracy(C, gamma)` → the CV accuracy of one setting.
""")

st.header("2️⃣ Our answer to the board")
col1, col2, col3 = st.columns(3)
col1.metric(f"Tuned SVM (C={best['C']:g}, gamma={best['gamma']:g})", f"{best['test_accuracy']:.1%}",
            f"{(best['test_accuracy'] - best['logistic_accuracy']) * 100:+.1f} pts vs logistic")
col2.metric("Logistic regression (last week)", f"{best['logistic_accuracy']:.1%}")
col3.metric("Baseline: everybody comes back", f"{best['baseline_accuracy']:.1%}")

st.markdown(f"""
**Tuning bought almost nothing.** The tuned SVM is only **{(best['test_accuracy'] - best['logistic_accuracy']) * 100:.1f} points**
better than the logistic regression on the test part - that is about **{round((best['test_accuracy'] - best['logistic_accuracy']) * len(tuner.X_test_))} customers**
out of {len(tuner.X_test_)} - while the cross-validation score wobbles by **± {tuner.noise() * 100:.1f} points** between folds.
The difference is **smaller than the noise**: keep the simple logistic regression.
""")

st.subheader("The grid: mean CV accuracy (rows C, columns gamma)")
st.dataframe(tuner.results_.style.format("{:.3f}").background_gradient(cmap="Greens", axis=None))
st.caption("Big gamma (10) = every customer gets their own little 'bubble' → the SVM memorises the training "
           "customers and the CV accuracy drops to ~60%, close to the baseline. That is overfitting.")

st.header("🎛️ Try it yourself")
left, right = st.columns(2)
C = left.select_slider("C (how hard the SVM tries to fit every training customer)",
                       options=list(tuner.C_values), value=1)
gamma = right.select_slider("gamma (how small each customer's area of influence is)",
                            options=list(tuner.gamma_values), value=0.1)
acc = tuner.accuracy(C, gamma)
st.metric(f"CV accuracy with C={C:g}, gamma={gamma:g}", f"{acc:.1%}",
          f"{(acc - best['baseline_accuracy']) * 100:+.1f} pts vs baseline")

st.header("3️⃣ Is our number real? + what the AI got wrong")
st.markdown(f"""
- **The gain is within the noise:** {(best['test_accuracy'] - best['logistic_accuracy']) * 100:.1f} points on {len(tuner.X_test_)} test
  customers vs a CV std of {tuner.noise() * 100:.1f} points - another random split could easily reverse the order.
- The **best setting** was chosen on the CV of the training part; the CV accuracy of the winner is slightly optimistic,
  because we picked the maximum of 16 noisy numbers. The test score is the honest one (used once).
- **AI:** the AI assumed the baseline was "nobody comes back" - but 58% of our customers DO return, so the
  baseline is "everybody comes back". Our hand-check test caught it.
""")

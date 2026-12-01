"""Group 2 - Can tuning make our return model better?"""
import streamlit as st

from ml_base import load_customers
from w03_group2_svm_tuner import ReturnTuner          # <- YOUR module and YOUR class

st.title("Can tuning make our return model better?")
st.caption("Card 2 · Team: Yevhenii, Dzmitry, Jarosław")


@st.cache_resource                                   # trained ONCE - not on every click
def get_model():
    return ReturnTuner(load_customers()).fit()     # <- your table + your arguments


model = get_model()
scores = model.best()
gain = (scores["test_accuracy"] - scores["logistic_accuracy"]) * 100

st.header("1️⃣ What we built")
st.markdown("""
We used five purchase features to predict whether a customer would come back.
`fit()` compares C and gamma across five folds and `accuracy(C, gamma)` shows the score for one setting.
""")

st.header("2️⃣ Our answer to the board")
col1, col2, col3 = st.columns(3)
col1.metric("Tuned SVM", f"{scores['test_accuracy']:.2%}")
col2.metric("Logistic regression", f"{scores['logistic_accuracy']:.2%}")
col3.metric("Majority baseline", f"{scores['baseline_accuracy']:.2%}")
# st.pyplot(model.plot().figure)                    # a chart from your class (plot() returns an Axes)
st.markdown(
    f"The tuned SVM gained {gain:.2f} percentage points on our test set. "
    f"Across the same five validation folds, the difference ranged from "
    f"{model.cv_gains_.min() * 100:+.2f} to {model.cv_gains_.max() * 100:+.2f} points. "
    "Each model won on some folds, so we'd keep logistic regression for now."
)
st.write("Mean cross-validation accuracy")
st.dataframe(model.results_.style.format("{:.3f}"))

st.header("🎛️ Try it yourself")
C = st.select_slider("C", options=model.results_.index.tolist(), value=scores["C"])
gamma = st.select_slider("gamma", options=model.results_.columns.tolist(), value=scores["gamma"])
st.metric("Cross-validation accuracy", f"{model.accuracy(C, gamma):.1%}")

st.header("3️⃣ Is our number real? + what the AI got wrong")
st.markdown("""
- These customers came from one shop in 2010–2011. Different shoppers or seasons could produce different scores.
- **AI:** Our first version let `returned` into the feature list, which gave the model the answer. We added a check that rejects it.
""")

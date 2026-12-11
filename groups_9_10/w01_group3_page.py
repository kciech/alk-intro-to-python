"""Group 3 - How long should a neural network learn?"""
import pandas as pd
import streamlit as st

from ml_base import load_titanic
from w01_group3_early_stop import TrainingCurve

st.title("⏱️ How long should a neural network learn?")
st.caption("Card 3 · Team: Adrian, Filip, Adrda")


@st.cache_resource                                   # trained ONCE per network size - not on every click
def get_curve(hidden):
    return TrainingCurve(load_titanic(), hidden=hidden, epochs=300).fit()


sizes = {"big: 2 layers × 256 neurons": (256, 256), "small: 1 layer × 16 neurons": (16,)}
choice = st.radio("Network size", list(sizes), horizontal=True)
curve = get_curve(sizes[choice])
report = curve.report()

st.header("1️⃣ What we built")
st.markdown(f"""
`TrainingCurve(titanic, hidden, epochs)` trains a neural network on the Titanic passengers **one epoch at a time**
(`partial_fit`) and records the accuracy after every epoch.
The passengers are split three ways: **{curve.n_train_} train** (learn) · **{curve.n_val_} validation** (choose when to stop) ·
**{curve.n_test_} test** (the exam - only reported, never used for choosing).
`.fit()` → the learning curve · `.best_epoch()` → when to stop · `.report()` → the key numbers · `.plot()` → the chart
""")

st.header("2️⃣ Our answer to the board")
c1, c2, c3 = st.columns(3)
c1.metric("Stop after (best validation epoch)", report["best_epoch"])
c2.metric("Test accuracy at that epoch", f"{report['test_at_best']:.1%}")
c3.metric("Test accuracy after all 300 epochs", f"{report['test_at_end']:.1%}")
st.pyplot(curve.plot().figure)
st.markdown(f"""
The validation accuracy is best after **{report['best_epoch']} epochs**. After that the **train** accuracy keeps rising
(to {report['train_at_end']:.1%}) - the network starts to **memorise** the training passengers - while the validation accuracy stops improving or drops.
On the test passengers the difference between stopping early and training 300 epochs is small (a few passengers),
so the main reason to stop early is: **same quality, much less training**.
""")

st.header("🎛️ Try it yourself")
n = st.slider("Stop after N epochs", 1, len(curve.results_), report["best_epoch"])
row = curve.results_.loc[n]
d1, d2, d3 = st.columns(3)
d1.metric("Train accuracy", f"{row['train_accuracy']:.1%}")
d2.metric("Validation accuracy", f"{row['val_accuracy']:.1%}")
d3.metric("Gap (train - validation)", f"{row['train_accuracy'] - row['val_accuracy']:+.1%}")

st.header("3️⃣ Is our number real? + what the AI got wrong")
st.markdown(f"""
- The validation part has only **{curve.n_val_} passengers** - one passenger more or less right moves the accuracy by
  {1 / curve.n_val_:.1%}. The "best epoch" is the maximum of a noisy line, so it is a bit **too optimistic**: the test part
  ({report['test_at_best']:.1%}) is lower than the best validation score ({report['val_accuracy']:.1%}).
- One train/validation split and one random seed - another split could pick a different epoch.
- **AI:** [write one concrete moment when the AI's code was wrong or misleading]
""")

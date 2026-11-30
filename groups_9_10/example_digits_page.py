"""Example - Can a neural network read handwriting?

The EXAMPLE page of classes 9+10, built in class (Part 3). Every group page follows the same plan:
1 What we built  ·  2 Our answer + the proof  ·  Try it yourself  ·  3 Is our number real?
New: @st.cache_resource - the network is trained ONCE, not on every click.
"""
import time

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

from ml_base import PIXELS, load_digits_table, show_digit


@st.cache_resource                     # train once; every later click reuses the same network
def train_network():
    digits = load_digits_table()
    X, y = digits[PIXELS].to_numpy(), digits["digit"].to_numpy()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0, stratify=y)
    start = time.time()
    net = MLPClassifier(hidden_layer_sizes=(64,), max_iter=500, random_state=0).fit(X_train / 16, y_train)
    seconds = time.time() - start
    baseline = DummyClassifier().fit(X_train, y_train).score(X_test, y_test)
    return net, X_test, y_test, baseline, seconds, len(X_train)


net, X_test, y_test, baseline, seconds, n_train = train_network()
accuracy = net.score(X_test / 16, y_test)

st.title("✍️ Can a neural network read handwriting?")
st.caption("Example page · built live in class · Team: the instructor")

st.header("1️⃣ What we built")
st.markdown(
    f"""
A **neural network** (`MLPClassifier`, one hidden layer of 64 neurons) that reads one handwritten digit:
an image of 8 × 8 = 64 pixels (0 = white … 16 = black). Trained on {n_train:,} images in {seconds:.1f} s,
tested on **{len(X_test)} images it had never seen**.
"""
)

st.header("2️⃣ Our answer")
col1, col2, col3 = st.columns(3)
col1.metric("Accuracy on the test images", f"{accuracy:.1%}")
col2.metric("Baseline: always the most frequent digit", f"{baseline:.1%}")
col3.metric("A 6-digit order number all right", f"{accuracy ** 6:.0%}")      # every digit must be right

st.header("🎛️ Try it yourself")
left, right = st.columns([1, 2])
number = left.slider("Test image number", 0, len(X_test) - 1, 12)
noise = left.slider("Dirt on the scan (noise)", 0, 8, 0)
rng = np.random.default_rng(number)                                   # the same dirt for the same image
image = np.clip(X_test[number] + rng.normal(0, noise, 64), 0, 16)    # noise = 0 -> the original image
probabilities = net.predict_proba(image.reshape(1, 64) / 16)[0]      # ONE image -> a table with ONE row, /16 like in training
left.pyplot(show_digit(image, title=f"real: {y_test[number]}").figure)
right.metric("The network reads", int(np.argmax(probabilities)))
right.caption(f"{probabilities.max():.0%} sure - the probability of every digit:")
right.bar_chart(pd.Series(probabilities, index=[str(d) for d in range(10)], name="probability"))

st.header("3️⃣ Is our number real?")
st.markdown(
    """
- **97% per digit is not 97% per order:** a 6-digit number is read completely right only ~85% of the time.
- All 1,797 images were written by only **13 people** - training and test images come from the same hands. A new customer's handwriting may be harder.
- Move the *dirt* slider: with noise 4 the accuracy drops to ~90%, with 6 to ~66%. Real scans are not this clean.
- **What the AI got wrong:** Copilot passed the image to the network without dividing by 16 - it still worked for most images,
  so nobody noticed; but test image 12 (an 8) was read as a 1. *Prepare new data exactly like the training data.*
"""
)

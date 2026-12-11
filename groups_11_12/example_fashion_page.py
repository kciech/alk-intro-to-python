"""Example - Can a network sort photos of clothes?

The EXAMPLE page of classes 11+12, built in class (Part 3). Every group page follows the same plan:
1 What we built  ·  2 Our answer + the proof  ·  Try it yourself  ·  3 Is our number real?
New: the networks were trained with Keras in the notebook and saved as .npz files (save_network);
the page loads them with load_network() and computes with NumPy only - no TensorFlow on the server.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from ml_base import FASHION_LABELS, load_fashion, load_network, show_image

HERE = Path(__file__).resolve().parent             # the folder of this page: the .npz files are next to it


@st.cache_resource                                 # load once; every later click reuses the same networks
def get_networks():
    return {"dense": load_network(HERE / "example_dense.npz"), "cnn": load_network(HERE / "example_cnn.npz")}


@st.cache_data                                     # the test photos: loaded once
def get_photos():
    _, X_test, _, y_test = load_fashion()
    return X_test, y_test


@st.cache_data
def accuracy(name):
    X_test, y_test = get_photos()
    return float((get_networks()[name].predict(X_test) == y_test).mean())


def shift(image, pixels):
    """Move ONE photo `pixels` to the right (negative = left); the empty columns are black (0) - no wrap-around."""
    moved = np.zeros_like(image)
    if pixels > 0:
        moved[:, pixels:] = image[:, :-pixels]
    elif pixels < 0:
        moved[:, :pixels] = image[:, -pixels:]
    else:
        moved[:] = image
    return moved


networks = get_networks()
X_test, y_test = get_photos()

st.title("👕 Can a network sort photos of clothes?")
st.caption("Example page · built live in class · Team: the instructor")

st.header("1️⃣ What we built")
st.markdown(
    f"""
Two **Keras** networks that sort a photo of 28 × 28 pixels into 10 kinds, trained on 8,000 photos (+ 2,000 to validate),
tested on **{len(X_test):,} photos they had never seen**:
- a **dense** network (every pixel connected to 64 neurons): {networks['dense'].n_params:,} weights
- a **convolutional** network (**CNN**: 16 + 32 small 3 × 3 filters slide over the photo, then 64 neurons): {networks['cnn'].n_params:,} weights

Trained in the notebook, saved with `save_network()`, loaded here with `load_network()` - the page multiplies the saved
weights with NumPy. No TensorFlow on this server.
"""
)

st.header("2️⃣ Our answer")
col1, col2, col3 = st.columns(3)
col1.metric("CNN - accuracy on the test photos", f"{accuracy('cnn'):.1%}")
col2.metric("Dense network", f"{accuracy('dense'):.1%}")
col3.metric("Baseline: always the same kind", "10.0%")

history = pd.DataFrame(networks["cnn"].history)                   # the learning curve, saved together with the network
fig, ax = plt.subplots(figsize=(6, 2.6))
epochs = range(1, len(history) + 1)
ax.plot(epochs, history["accuracy"], "o", markersize=4, label="training")       # dots
ax.plot(epochs, history["val_accuracy"], "-", label="validation")              # a line
ax.set(xlabel="epoch", ylabel="accuracy", title="How the CNN learned (10 epochs)")
ax.legend()
st.pyplot(fig)

st.header("🎛️ Try it yourself")
left, right = st.columns([1, 2])
number = left.slider("Test photo number", 0, len(X_test) - 1, 0)
pixels = left.slider("Move the photo (pixels to the right)", -6, 6, 0)
image = shift(X_test[number], pixels)
left.pyplot(show_image(image, title=f"real: {FASHION_LABELS[y_test[number]]}").figure)
choice = right.radio("Network", ["cnn", "dense"], horizontal=True)
probabilities = networks[choice].predict_proba(image)[0]          # ONE photo -> one row of 10 probabilities
right.metric(f"The {choice} network reads", FASHION_LABELS[int(np.argmax(probabilities))],
             f"{probabilities.max():.0%} sure", delta_color="off")
right.bar_chart(pd.Series(probabilities, index=FASHION_LABELS, name="probability"), horizontal=True)

st.header("3️⃣ Is our number real?")
st.markdown(
    """
- 86% on photos of the **same** kind as the training photos: centred, gray, 28 × 28, plain background. A customer's phone photo is none of that.
- Move a photo by 3 pixels: the dense network drops to **28%**, the CNN to **44%** - better, but not safe. Card 2 shows the fix
  (train on moved photos).
- **Shirts** are read right only ~60% of the time (mixed up with T-shirts, coats and pullovers) - a person should check them (Card 5).
- **What the AI got wrong:** Copilot "moved" the photo with `np.roll` - the pixels pushed out on the right came back on the left.
  The photo looked fine at a glance; the test with the empty columns caught it.
"""
)

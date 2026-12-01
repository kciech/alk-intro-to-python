"""Group 1 - Can a network read handwritten order numbers?"""

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from ml_base import load_digits_table, show_digit
from w01_group1_digit_reader import DigitReader

st.title("Can a network read handwritten order numbers?")
st.caption("Classes 9+10 · w01 · Group 1 · Maksym, Szymon, Maciej")


@st.cache_resource
def get_reader():
    """Train once and reuse the reader when the sliders change."""
    return DigitReader(load_digits_table()).fit()


reader = get_reader()
results = reader.results_

st.header("What we built")
st.write(
    f"A neural network reads one digit at a time from an 8 × 8 image. "
    f"We scaled the pixel values to 0–1, trained on {results['n_train']:,} images "
    f"and evaluated the reader on {results['n_test']:,} held-out images."
)

st.header("Our answer to the board")
model_col, baseline_col, order_col = st.columns(3)
model_col.metric("Digit accuracy", f"{results['accuracy']:.2%}")
baseline_col.metric("Most-frequent digit baseline", f"{results['baseline_accuracy']:.2%}")
order_col.metric("Six digits correct, estimated", f"{results['accuracy'] ** 6:.1%}")
st.caption(
    "The six-digit estimate assumes each digit has the same accuracy and errors are independent."
)
st.write(
    "Use the network to suggest an order number and have someone confirm it before processing. "
    "Even on clean images, a single incorrect digit can send an order to the wrong record."
)
with st.expander("Which digits are confused?"):
    st.caption("Rows are the actual digits. Columns are what the network read.")
    st.dataframe(reader.confusion())

st.header("Try it yourself")
sample_col, noise_col = st.columns(2)
sample = sample_col.slider("Test image", 1, results["n_test"], 1)
noise = noise_col.slider("Scan noise (standard deviation)", 0.0, 8.0, 0.0, 0.5)
clean_pixels = reader.X_test_.iloc[sample - 1].to_numpy()
rng = np.random.default_rng(sample)
pixels = np.clip(clean_pixels + rng.normal(0, noise, 64), 0, 16)

image_col, result_col = st.columns([1, 2])
figure = show_digit(pixels).figure
image_col.pyplot(figure)
plt.close(figure)
expected = int(reader.y_test_.iloc[sample - 1])
predicted = reader.predict(pixels)
result_col.metric("Network reads", str(predicted))
result_col.caption(f"Actual digit: {expected}")
probabilities = reader.probabilities(pixels).rename("Probability").to_frame()
probabilities.index = probabilities.index.astype(str)
probabilities.index.name = "Digit"
result_col.bar_chart(probabilities, y="Probability", x_label="Digit", y_label="Probability")

st.header("How much should we trust the estimate?")
st.write(
    "The test data contains already cropped digits. Real forms can have touching digits, "
    "blur or scanner problems that affect several digits on the same form. "
    "Before using this on actual mail, measure whole-order accuracy on real scans."
)
st.caption(
    "AI check. An early input check let NumPy discard the imaginary part of invalid complex "
    "pixel values. The reader now rejects those inputs, and a test checks that it does."
)

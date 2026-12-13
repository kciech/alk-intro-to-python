"""Group 1 - Can a network read handwritten order numbers?"""
import numpy as np                                                   # for the noise (dirt on the scan)
import streamlit as st                                               # the web page library

from ml_base import load_digits_table, show_digit                    # the data + drawing one digit
from w03_group1_digit_reader import DigitReader                      # OUR module and OUR class

st.title("✍️ Can a network read handwritten order numbers?")
st.caption("Card 1 · Team: Cristina, Natalia, Agata, Darya")


@st.cache_resource                                                   # trained ONCE per network size, not on every click
def get_model(hidden):
    return DigitReader(load_digits_table(), hidden=hidden).fit()     # create + train our class


sizes = {"small (16 neurons)": (16,), "medium (64 neurons)": (64,), "big (256 neurons)": (256,)}   # menu text -> hidden
choice = st.selectbox("Network size", list(sizes), index=1)          # the user picks a size, start = medium
model = get_model(sizes[choice])                                     # the trained model for that size
results = model.results_                                             # the dict from fit()

st.header("1️⃣ What we built")
st.markdown(f"""
`DigitReader(digits, hidden, alpha)` - a neural network that reads one handwritten digit (8 × 8 = 64 pixels, 0-16).
`.fit()` → trains on {results["n_train"]:,} images, tests on **{results["n_test"]} images it never saw** ·
`.predict(image)` → the digit · `.probabilities(image)` → how sure it is · `.confusion()` → which digits get mixed up
""")

st.header("2️⃣ Our answer to the board")
col1, col2, col3 = st.columns(3)                                     # three numbers side by side
col1.metric("Accuracy on test images", f"{results['accuracy']:.1%}")
col2.metric("Baseline (always the same digit)", f"{results['baseline_accuracy']:.1%}")
col3.metric("Whole 6-digit order number right", f"{results['accuracy'] ** 6:.0%}")   # all 6 digits must be right
st.markdown("Per digit the network is very good, but a whole order number has **6 chances to make a mistake**. "
            "Mistakes the network made on the test images (rows = real digit, columns = what it read):")
st.dataframe(model.confusion())                                      # the confusion table from our class

st.header("🎛️ Try it yourself")
left, right = st.columns([1, 2])                                     # narrow column for the image, wide for the chart
number = left.slider("Test image number", 0, results["n_test"] - 1, 12)   # which test image
noise = left.slider("Dirt on the scan (noise)", 0, 8, 0)             # 0 = clean image
rng = np.random.default_rng(number)                                  # same dirt for the same image every time
image = np.clip(model.X_test_[number] + rng.normal(0, noise, 64), 0, 16)   # add noise, keep pixels in 0-16
left.pyplot(show_digit(image, title=f"real: {model.y_test_[number]}").figure)   # draw the image
right.metric("The network reads", model.predict(image))              # OUR class reads the digit
right.bar_chart(model.probabilities(image))                          # OUR class: how sure for each digit

st.header("3️⃣ Is our number real? + what the AI got wrong")
st.markdown("""
- **Per digit is not per order:** about 97% per digit means only about 85% of 6-digit order numbers are read fully right.
- All 1,797 images come from only **13 people**, so train and test share the same handwriting. New customers may be harder.
- **Dirty scans:** with noise 4 the accuracy drops clearly (move the slider and watch the probabilities). Real scans are not this clean.
- **AI:** Claude's first version of this page left our team line as a placeholder with angle brackets (`<Cristina, Agata, ...>`) - we caught it and wrote our first names. We did not trust its numbers either: we checked 0.973⁶ ≈ 85% by hand.
""")

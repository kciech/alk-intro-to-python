"""Group 4 - Can AI automatically sort clothes?"""

from pathlib import Path

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from ml_base import FASHION_LABELS, load_fashion, load_network, show_image
from w01_group4_clothes_sorter import ClothesSorter

HERE = Path(__file__).resolve().parent

st.title("👕 Can AI automatically sort clothes?")

st.caption("Group 4 · Card 1 · Team: Emaan, Lakshita, Nikolaos, Paulina")


@st.cache_resource
def get_models():
    _, X_test, _, y_test = load_fashion()

    cnn_network = load_network(
        HERE / "w01_group4_cnn.npz"
    )

    dense_network = load_network(
        HERE / "w01_group4_dense.npz"
    )

    cnn = ClothesSorter(
        X_test, y_test, cnn_network
    ).fit()

    dense = ClothesSorter(
        X_test, y_test, dense_network
    ).fit()

    return cnn, dense


cnn, dense = get_models()

# SECTION 1
st.header("1. What we built")

st.markdown("""
Our second-hand clothing shop needs to automatically
classify customer photos into ten clothing categories.

We trained and compared two neural networks:

- A Dense neural network.
- A Convolutional Neural Network (CNN).

Both networks were evaluated on 2,000 independent
Fashion-MNIST test images.

Our ClothesSorter class measures accuracy, identifies
weak categories and investigates classification mistakes.
""")

# SECTION 2
st.header("2. Our answer to the board")

col1, col2, col3 = st.columns(3)

col1.metric(
    "CNN accuracy",
    f"{cnn.results_['accuracy']:.1%}"
)

col2.metric(
    "Dense accuracy",
    f"{dense.results_['accuracy']:.1%}"
)

col3.metric(
    "Baseline",
    f"{cnn.results_['baseline_accuracy']:.1%}"
)

improvement = (
    cnn.results_["accuracy"]
    - dense.results_["accuracy"]
) * 100

st.success(
    f"The CNN improves overall accuracy by "
    f"{improvement:.1f} percentage points."
)

st.subheader("Accuracy by clothing category")

comparison = pd.DataFrame({
    "CNN": cnn.per_kind(),
    "Dense": dense.per_kind()
}).sort_values("CNN")

st.bar_chart(comparison)

st.dataframe(
    comparison.style.format("{:.1%}"),
    use_container_width=True
)

# Business threshold
threshold = st.slider(
    "Required category accuracy",
    min_value=50,
    max_value=100,
    value=90,
    step=5
) / 100

reliable = comparison.index[
    comparison["CNN"] >= threshold
].tolist()

review = comparison.index[
    comparison["CNN"] < threshold
].tolist()

left, right = st.columns(2)

with left:
    st.markdown("**Candidates for automatic sorting**")

    for item in reliable:
        st.write("✅", item)

with right:
    st.markdown("**Categories requiring review**")

    for item in review:
        st.write("⚠️", item)

st.caption(
    "This threshold measures accuracy within actual "
    "categories. Real deployment requires further "
    "validation and a reliable review policy."
)

# Biggest mistakes
st.subheader("Where does the CNN make mistakes?")

k = st.slider(
    "Number of mistakes to display",
    min_value=1,
    max_value=10,
    value=5
)

st.dataframe(
    cnn.most_confused(k),
    use_container_width=True
)

with st.expander("View complete confusion matrix"):
    st.dataframe(
        cnn.confusion(),
        use_container_width=True
    )

# Comparison
st.subheader("Is CNN better for every category?")

dense_better = comparison[
    comparison["Dense"] > comparison["CNN"]
]

st.dataframe(
    dense_better.style.format("{:.1%}"),
    use_container_width=True
)

st.write(
    "The CNN performs better overall, but the Dense "
    "network performs better for some categories. "
    "Overall accuracy alone can hide important weaknesses."
)

# Interactive photo widget
st.subheader("Try it yourself")

choice = st.radio(
    "Choose a network",
    ["CNN", "Dense"],
    horizontal=True
)

model = cnn if choice == "CNN" else dense

number = st.slider(
    "Select a test photo",
    0,
    len(model.images) - 1,
    0
)

photo = model.images[number]

actual = FASHION_LABELS[model.labels[number]]

name, probability = model.read(photo)

left, right = st.columns(2)

with left:
    fig, ax = plt.subplots(figsize=(3, 3))

    show_image(
        photo,
        ax=ax,
        title=f"Actual: {actual}"
    )

    st.pyplot(fig)
    plt.close(fig)

with right:
    st.metric("Predicted category", name)

    st.metric(
        "Model confidence",
        f"{probability:.1%}"
    )

    if name == actual:
        st.success("Correct classification")
    else:
        st.error("Incorrect classification")

probabilities = model.network.predict_proba(photo)[0]

probability_table = pd.Series(
    probabilities,
    index=FASHION_LABELS,
    name="Probability"
).sort_values(ascending=False)

st.bar_chart(probability_table)

# SECTION 3
st.header("3. Can we trust our results?")

st.markdown("""
### Business recommendation

The CNN is a promising tool for assisting clothing
classification, but it should not replace human
review completely.

Shirts are particularly difficult to classify, and
the Dense network performs better on shirts and sneakers.

### Limitations

- Fashion-MNIST images are only 28 × 28 pixels.
- Real customer photos may contain complex backgrounds.
- Lighting, colours and camera angles may vary.
- Model confidence is not a guarantee of correctness.
- Performance on benchmark data does not guarantee
  equivalent performance on customer photographs.

### AI disclosure

We used AI to assist with implementing the module,
writing tests and developing the website.

During development, the initial import failed because
Python could not locate our module. We corrected the
module search path and independently verified the
model accuracy using automated tests.
""")

st.divider()

st.caption(
    "Group 4 · Fashion-MNIST · Keras training "
    "and NumPy-based network evaluation"
)

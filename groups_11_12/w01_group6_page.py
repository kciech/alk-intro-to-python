"""Group 6 - Which network is good enough and cheapest for our server?"""
from pathlib import Path

import matplotlib.pyplot as plt
import streamlit as st

from ml_base import FASHION_LABELS, load_fashion, load_network, show_image
from w01_group6_network_menu import NetworkMenu

HERE = Path(__file__).resolve().parent

st.title("🍽️ Which network is good enough — and cheapest for our free server?")
st.caption("Card 6 · Team: Mati, Adrian, Filip")


@st.cache_resource
def get_model():
    _, X_test, _, y_test = load_fashion()
    networks = {
        "dense16": load_network(HERE / "w01_group6_dense16.npz"),
        "dense256": load_network(HERE / "w01_group6_dense256.npz"),
        "cnn8": load_network(HERE / "w01_group6_cnn8.npz"),
        "cnn32": load_network(HERE / "w01_group6_cnn32.npz"),
    }
    return NetworkMenu(X_test, y_test, networks).fit()


model = get_model()

st.header("1️⃣ What we built")
st.markdown(
    f"""
`NetworkMenu(X_test, y_test, networks)` compares four trained **Keras** networks (two dense, two convolutional)
on the **{len(model.images):,} unseen test photos** (each trained for 10 epochs on 10,000 photos, then saved as
`.npz` and executed with NumPy only):
- `.fit()` times every network and builds the menu table (`weights`, `file_kb`, `accuracy`, `ms_per_1000`), sorted by weights
- `.cheapest(min_accuracy)` picks the smallest-weight network that reaches a target accuracy
- `.accuracy_per_kind()` compares accuracy across all 10 clothing kinds
- `.read_one(image)` shows what every network in the menu predicts for a single photo
- `.plot()` plots test accuracy against the number of weights on a log scale
"""
)

st.header("2️⃣ Our answer to the board")
left, right = st.columns([1.1, 1.2])
with left:
    st.subheader("Network menu")
    st.dataframe(model.results_)
with right:
    st.subheader("Weights vs accuracy")
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    model.plot(ax=ax)
    st.pyplot(fig)
    plt.close(fig)

st.subheader("Find the cheapest network for your target accuracy")
min_acc = st.slider("Minimum test accuracy", min_value=0.70, max_value=0.95, value=0.85, step=0.01)
best_name = model.cheapest(min_acc)

col1, col2, col3, col4 = st.columns(4)
if best_name is not None:
    row = model.results_.loc[best_name]
    col1.metric("Cheapest network", best_name)
    col2.metric("Weights", f"{int(row['weights']):,}")
    col3.metric("Test accuracy", f"{row['accuracy']:.1%}")
    col4.metric("Speed (ms / 1,000)", f"{row['ms_per_1000']:.1f} ms")
else:
    col1.metric("Cheapest network", "None")
    col2.metric("Weights", "—")
    col3.metric("Test accuracy", f"Max {model.results_['accuracy'].max():.1%}")
    col4.metric("Speed (ms / 1,000)", "—")

cheapest_85 = model.cheapest(0.85)
st.markdown(
    f"""
- **Bigger is not always better in every dimension:** a CNN uses far fewer weights than `dense256`
  because its small 3 × 3 filters are reused at hundreds of positions across the photo — which makes it
  lighter on memory and disk, **but slower** per 1,000 photos than a single dense matrix multiplication.
- **At the board's 85% target:** the cheapest qualifying network is **`{cheapest_85}`**.
"""
)

with st.expander("Accuracy per clothing kind (which kinds does a bigger network fix?)"):
    st.dataframe(model.accuracy_per_kind())

st.header("🎛️ Try it yourself")
left_try, right_try = st.columns([1, 1.6])
number = left_try.slider("Test photo", 0, len(model.images) - 1, 0)
photo = model.images[number]
real_kind = FASHION_LABELS[int(model.labels[number])]

fig_img, ax_img = plt.subplots(figsize=(2.4, 2.4))
show_image(photo, ax=ax_img, title=f"real: {real_kind}")
left_try.pyplot(fig_img)
plt.close(fig_img)

right_try.subheader("What every network reads")
right_try.dataframe(model.read_one(photo))

st.header("3️⃣ Is our number real? + what the AI got wrong")
st.markdown(
    """
- **Test photos vs customer photos:** All four networks were tested on clean, centred 28 × 28 grayscale Zalando
  photos on a plain black background. Real phone photos from customers will have lighting changes, backgrounds,
  and off-centre garments, so real-world accuracy would be lower.
- **Server speed caveat:** `ms_per_1000` is measured on the current machine's CPU in pure NumPy. The free Streamlit
  server shares CPU resources and can be slower, even though the relative cost (CNNs doing many sliding-window
  operations vs dense doing one matrix multiply) stays the same.
- **Hard clothing kinds & test noise:** Even the biggest network still struggles most with visually similar tops
  (`Shirt`, `T-shirt/top`, `Pullover`, `Coat`), and 2,000 test photos still carry ~0.8–0.9 percentage points of sampling noise.
- **AI:** When drafting tests and edge-case checks, we verified that `cheapest(True)` would silently work in Python
  because `bool` is a subclass of `int` (`True == 1`), and that `accuracy_per_kind()` needed `.reindex(FASHION_LABELS)`
  so small test slices don't drop missing classes. We added explicit guards and tests for both.
"""
)

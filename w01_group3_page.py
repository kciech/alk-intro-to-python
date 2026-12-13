"""Group 3 - Can we trust it: where does the network look?"""
from pathlib import Path

import matplotlib.pyplot as plt
import streamlit as st

from ml_base import FASHION_LABELS, load_fashion, load_network
from w01_group3_cnn_explainer import CNNExplainer

HERE = Path(__file__).resolve().parent                          # the folder groups_11_12/ - our .npz file is here

st.title("🔍 Can we trust it: where in the photo does the network look?")
st.caption("Card 3 · Team: Maciej, Itan, Oskar")


@st.cache_resource                                              # load + fit ONCE - not on every click
def get_model():
    _, X_test, _, y_test = load_fashion()
    network = load_network(HERE / "w01_group3_cnn.npz")
    return CNNExplainer(X_test, y_test, network, patch=4, per_kind=20).fit()


model = get_model()
n_photos = len(model.images)
n_mistakes = len(model.mistakes())

st.header("1️⃣ What we built")
st.markdown(f"""
`CNNExplainer(X_test, y_test, network, patch=4, per_kind=20)` - it checks **where** in a photo our CNN looks, with **occlusion**:
cover one 4 × 4 square of the photo with black and measure how much the probability of the **real** kind drops.
A big drop = *this square mattered*. A photo of 28 × 28 pixels has 7 × 7 = 49 squares.

The network: a CNN (16 + 32 filters of 3 × 3, then 64 neurons), trained with Keras on 8,000 photos (+ 2,000 to validate),
10 epochs, {model.network.n_params:,} weights. This page uses it with NumPy only.

- `.fit()` → reads all {n_photos:,} test photos + the **average map** of every kind (the first 20 photos of each kind)
- `.importance(i)` → the 7 × 7 map of photo *i* · `.hot_squares(kind)` → its most important squares
- `.mistakes()` → the photos it reads wrong · `.feature_maps(i)` → what the 16 filters of the first layer see · `.plot(i)`
""")

st.header("2️⃣ Our answer to the board")
col1, col2, col3 = st.columns(3)
col1.metric("Accuracy on the test photos", f"{1 - n_mistakes / n_photos:.1%}")
col2.metric("Photos it reads wrong", f"{n_mistakes} of {n_photos:,}")
col3.metric("Baseline: always the same kind", "10.0%")

fig, axes = plt.subplots(2, 5, figsize=(10, 4.4))
for ax, (kind, a_map) in zip(axes.flat, model.results_.items()):
    ax.imshow(a_map, cmap="Reds", vmin=0)
    ax.set_title(kind, fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])
fig.suptitle("Average importance map of every kind (red = covering this square hurts the most)", fontsize=10)
fig.tight_layout()
st.pyplot(fig)
plt.close(fig)

left, right = st.columns([1, 1])
kind = left.selectbox("Choose a kind", list(model.results_), index=FASHION_LABELS.index("Sneaker"))
fig, ax = plt.subplots(figsize=(3, 3))
ax.imshow(model.results_[kind], cmap="Reds", vmin=0)
ax.set(title=f"average map: {kind}", xlabel="col", ylabel="row")
left.pyplot(fig)
plt.close(fig)
right.markdown(f"**The 3 most important squares of *{kind}*** (row 0 = top, col 0 = left):")
right.dataframe(model.hot_squares(kind, k=3), hide_index=True)

st.markdown("""
**Our answer:** mostly **yes** - where it is sure, it looks at places a person would look too:
- **Sneaker:** the middle band of the shoe (the body + the sole line) · **Ankle boot:** the high part at the ankle - exactly
  what makes a boot different from a sneaker.
- **Shirt:** the middle of the chest (the buttons) · **Pullover:** the sleeves at the side.
- **Bag:** the body of the bag - **not** the handle. A person would look at the handle first.
- **Trouser:** the gap between the legs - but covering one square hardly changes anything: trousers are too easy.

The **mistakes** are mostly tops (Shirt, Coat, T-shirt). There the network looks at the right place (the chest) and still decides
wrong: at 28 × 28 pixels you can't see buttons or a zip. So the shop can trust it for **shoes, bags and trousers**, but a person
should check **shirts, coats and T-shirts** (almost half of the shirts are read wrong).
""")

st.header("🎛️ Try it yourself")
only_mistakes = st.checkbox("Show only the photos the network reads WRONG")
if only_mistakes:
    index = st.select_slider("Test photo (only mistakes)", options=[int(i) for i in model.mistakes()])
else:
    index = st.slider("Test photo", 0, n_photos - 1, 0)

fig = model.plot(index)
st.pyplot(fig)
plt.close(fig)

st.subheader("What the 16 filters of the first Conv2D layer see in this photo")
maps = model.feature_maps(index)                                 # (26, 26, 16)
fig, axes = plt.subplots(2, 8, figsize=(10, 2.8))
for f, ax in enumerate(axes.flat):
    ax.imshow(maps[:, :, f], cmap="viridis")
    ax.set_title(f"filter {f}", fontsize=8)
    ax.set_xticks([])
    ax.set_yticks([])
fig.tight_layout()
st.pyplot(fig)
plt.close(fig)
st.caption("Bright = the filter reacts strongly here. Some filters find edges (left / right / top), some the bright surface.")

st.header("3️⃣ Is our number real? + what the AI got wrong")
st.markdown("""
- **Covering black with black changes nothing.** About 30% of all squares are pure background: their importance is
  *always exactly 0*, even if the network uses the **shape of the outline** (where the background is). Occlusion can't show that.
- **One square at a time:** if two squares carry the same information (e.g. both sleeves), covering one of them changes little -
  so the map can say "not important" for a square that is.
- **Only 20 photos per kind** make an average map; another 20 photos give a slightly different map.
- Our test photos are centred, gray, 28 × 28, on an empty background. A customer's phone photo is not - there the network may look
  at a totally different place.
- **AI:** the card says *every method except `fit()` calls `check_fitted()`* - but `fit()` needs the importance maps itself,
  so the AI's plan would have made `fit()` crash with a `RuntimeError`. We moved the computation into a helper that `fit()` uses.
  The AI's first "check by hand" covered square (0, 0) - pure background, so it gave 0 = 0 and checked nothing.
  And the AI's first answer on this page was written **before** we had the maps - we rewrote it from the real maps.
""")

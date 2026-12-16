"""Group 6.1 - Which network is good enough - and cheapest?"""
from pathlib import Path

import streamlit as st

from ml_base import FASHION_LABELS, load_fashion, load_network, show_image
from w03_group6_1_network_menu import NetworkMenu                 # OUR module and OUR class

HERE = Path(__file__).resolve().parent                          # the folder groups_11_12/ - our .npz files are in w03_group6_1/
NAMES = ["dense16", "dense256", "cnn8", "cnn32"]
TARGET = 0.85                                                   # the board wants at least 85%

st.title("🍽️ Which network is good enough - and cheapest for our free server?")
st.caption("Card 6 · Team: Jan, Lena")


@st.cache_resource                                              # load + fit ONCE - not on every click
def get_model():
    _, X_test, _, y_test = load_fashion()
    networks = {name: load_network(HERE / "w03_group6_1" / f"w03_group6_{name}.npz") for name in NAMES}
    return NetworkMenu(X_test, y_test, networks).fit()


model = get_model()
menu = model.results_                                           # sorted by weights: the cheapest first
smallest, biggest = menu.index[0], menu.index[-1]
best = menu["accuracy"].idxmax()
slowest = menu["ms_per_1000"].idxmax()
choice = model.cheapest(TARGET)
info = model.networks[NAMES[0]].info

st.header("1️⃣ What we built")
st.markdown(f"""
`NetworkMenu(X_test, y_test, networks)` compares **{len(menu)} networks** on the same **{len(model.images):,} photos they have
never seen**. Two are *dense* networks (one hidden layer with 16 or 256 neurons), two are *CNNs* (8 + 16 or 32 + 64 filters).
All four were trained with Keras on **{info.get("n_train", 10000):,} photos** for **{info.get("epochs", 10)} epochs**.

`.fit()` → every network reads all photos and is timed → the menu table · `.cheapest(min_accuracy)` → the network with the
fewest weights that is good enough · `.accuracy_per_kind()` → the accuracy on each of the 10 kinds · `.plot()` → the chart
""")

st.header("2️⃣ Our answer to the board")
col1, col2, col3 = st.columns(3)
if choice is None:
    col1.metric(f"Cheapest network with ≥ {TARGET:.0%}", "none")
else:
    col1.metric(f"Cheapest network with ≥ {TARGET:.0%}", choice, delta=f"{menu.loc[choice, 'accuracy']:.1%} accuracy",
                delta_color="off")
col2.metric("Best accuracy", f"{menu.loc[best, 'accuracy']:.1%}", delta=best, delta_color="off")
col3.metric("Weights: smallest → biggest", f"{menu.loc[smallest, 'weights']:,} → {menu.loc[biggest, 'weights']:,}")

left, right = st.columns([3, 2])
left.dataframe(menu)
right.pyplot(model.plot().figure)                                # the chart comes from our class

per_kind = model.accuracy_per_kind()
gain = (per_kind[best] - per_kind[smallest]).sort_values(ascending=False)
if choice is None:
    choice_text = f"**None** of our networks reaches {TARGET:.0%}. The best one is `{best}` with {menu.loc[best, 'accuracy']:.1%}."
else:
    choice_text = (f"`{choice}`: **{menu.loc[choice, 'weights']:,} weights**, a file of {menu.loc[choice, 'file_kb']} KB, "
                   f"{menu.loc[choice, 'accuracy']:.1%} of the test photos right.")
st.markdown(f"""
- **Is bigger always better?** No. `{biggest}` has the most weights ({menu.loc[biggest, 'weights']:,}) and reaches
  {menu.loc[biggest, 'accuracy']:.1%}; the best network is `{best}` with {menu.loc[best, 'accuracy']:.1%} and
  {menu.loc[best, 'weights']:,} weights. *How* the weights are used matters more than how many there are.
- **The cheapest network with at least {TARGET:.0%}?** {choice_text}
- **Fewer weights, but slower - why?** The slowest network here is `{slowest}`
  ({menu.loc[slowest, 'ms_per_1000']:,.0f} ms per 1,000 photos on this server, measured when the page started).
  A CNN stores one small filter (9 weights) only once, but **uses it at 26 × 26 = 676 places** of the photo. Weights are counted once;
  the multiplications are done again at every place.
- **Which kinds does a bigger network fix?** From `{smallest}` to `{best}` the biggest gains are
  **{gain.index[0]}** ({gain.iloc[0] * 100:+.1f} points) and **{gain.index[1]}** ({gain.iloc[1] * 100:+.1f} points).
""")
st.subheader("Accuracy per kind")
st.dataframe(per_kind)

st.header("🎛️ Try it yourself")
st.subheader("How good must the network be?")
minimum = st.slider("Minimum accuracy (%)", 50, 100, int(TARGET * 100))
name = model.cheapest(minimum / 100)                             # computed with our class
if name is None:
    st.warning(f"None of our {len(menu)} networks reads {minimum}% of the test photos right.")
else:
    row = menu.loc[name]
    a, b, c, d = st.columns(4)
    a.metric("Cheapest network", name)
    b.metric("Weights", f"{int(row['weights']):,}")
    c.metric("File", f"{int(row['file_kb'])} KB")
    d.metric("Accuracy", f"{row['accuracy']:.1%}")

st.subheader("What does every network read?")
number = st.slider("Test photo", 0, len(model.images) - 1, 0)
real = FASHION_LABELS[model.labels[number]]
left, right = st.columns([1, 2])
left.pyplot(show_image(model.images[number], title=f"real: {real}").figure)
for name in menu.index:
    read = FASHION_LABELS[model.predictions_[name][number]]      # predictions_ = what fit() stored for every photo
    right.write(f"**{name}** reads: **{read}** {'✅' if read == real else '❌'}")

st.header("3️⃣ Is our number real? + what the AI got wrong")
st.markdown(f"""
- **The time is not a fixed number.** It is measured once, on the computer that runs this page, and it changes from run to run.
  Only the big differences mean something (a CNN is many times slower than a dense network) - not the exact milliseconds.
- **One training run per network.** With another random start every accuracy moves a little. One standard deviation of a test on
  {len(model.images):,} photos is about 0.8 points, so two networks that are less than ~1.5 points apart are **not really different**.
- **We chose the network on the test photos.** The winner looks a bit better here than it will on new photos - and our photos
  are centred, gray and on a plain background. A customer's phone photo is not.
- **AI:** we asked Claude Code for the whole card. Its training script crashed at the first try (`No module named 'ml_base'` -
  it was started from the wrong folder), so the four networks had to be trained again. And `cheapest()` compares the accuracy
  **rounded to 3 decimals** (the number in the table) - at a limit like exactly 85.0% that rounding can decide.
""")

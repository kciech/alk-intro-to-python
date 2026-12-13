"""Group 5 - Can the network decide alone, and send the unsure photos to a person?"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from ml_base import FASHION_LABELS, load_fashion, load_network, show_image
from w01_group5_confidence_gate import ConfidenceGate

HERE = Path(__file__).resolve().parent                          # the folder groups_11_12/ - our .npz file is here

st.title("🚦 Can the network decide alone, and pass the unsure photos to a person?")
st.caption("Card 5 · Team: Maksym, Mateusz, Paulina")


@st.cache_resource                                              # load + fit ONCE - not on every click
def get_model():
    _, X_test, _, y_test = load_fashion()
    network = load_network(HERE / "w01_group5_cnn.npz")
    return ConfidenceGate(X_test, y_test, network).fit()


model = get_model()
TARGET = 0.97
best = model.threshold_for(TARGET)

st.header("1️⃣ What we built")
st.markdown(f"""
`ConfidenceGate(X_test, y_test, network)` takes the network's **highest probability** for a photo as its *confidence*.
A photo with confidence ≥ the threshold is sorted **automatically**; all other photos go to **a person**.
The network is the CNN from class (16 + 32 filters, then 64 neurons). It was trained with Keras for 10 epochs on 8,000 photos,
with 2,000 more for validation. We tested it here on **{len(model.images):,} test photos it had never seen**,
using NumPy only.

`.fit()` reads every photo once and builds the table · `.threshold_for(0.97)` finds the threshold the board needs ·
`.workload(threshold)` gives photos per day · `.decide(photo, threshold)` handles one photo · `.to_person_by_kind()` and
`.calibration()` answer the extra questions.
""")

st.header("2️⃣ Our answer to the board")
accuracy_all = float(model.correct_.mean())
col1, col2, col3 = st.columns(3)
col1.metric("The network alone, every photo", f"{accuracy_all:.1%}", "right", delta_color="off")
col2.metric(f"Threshold for {TARGET:.0%} right", "none in the table" if best is None else f"{best:.2f}")
if best is not None:
    row = model.results_.loc[best]
    col3.metric("Automatic decisions at this threshold", f"{row['automatic']:.1%}",
                f"{row['accuracy_automatic']:.1%} right", delta_color="off")

threshold = st.slider("Threshold: how sure must the network be to decide alone?", 0.50, 0.99,
                      float(best) if best is not None else 0.9, 0.01)
work = model.workload(threshold)
c1, c2, c3 = st.columns(3)
c1.metric("Automatic (of 1,000 photos a day)", work["automatic"])
c2.metric("To a person", work["to_person"])
c3.metric("Mistakes that slip through", work["expected_mistakes"])

left, right = st.columns([1, 1.3])
with left:
    st.subheader("The table")
    st.dataframe(model.results_)
with right:
    fig, ax = plt.subplots(figsize=(6, 3.6))
    model.plot(ax=ax)
    ax.axvline(threshold, color="gray", linestyle="--")
    st.pyplot(fig)
    plt.close(fig)

if best is not None:
    st.markdown(f"""
**Answer:** to get **{TARGET:.0%}** of the automatic decisions right, the network may decide alone only when it is at least
**{best:.0%}** sure. That is **{model.results_.loc[best, 'automatic']:.0%}** of the photos. Of 1,000 photos a day, a person checks
**{model.workload(best)['to_person']}**, and about **{model.workload(best)['expected_mistakes']}** wrong labels still slip through.
""")

st.subheader("Which kinds go to a person most often?")
st.bar_chart(model.to_person_by_kind(threshold), horizontal=True)

with st.expander("Is the network's \"90% sure\" really right 90% of the time?"):
    st.dataframe(model.calibration())
    st.markdown("When `accuracy` is close to `mean_confidence` in a band, the network's probabilities can be trusted. "
                "When accuracy is lower, the network is overconfident.")

st.header("🎛️ Try it yourself")
left_try, right_try = st.columns([1, 1.4])
number = left_try.slider("Test photo", 0, len(model.images) - 1, 0)
photo = model.images[number]
left_try.pyplot(show_image(photo, title=f"real: {FASHION_LABELS[model.labels[number]]}").figure)
decision = model.decide(photo, threshold)
right_try.metric("The network reads", decision["kind"], f"{decision['probability']:.1%} sure", delta_color="off")
if decision["decision"] == "automatic":
    right_try.success(f"Decided automatically (≥ {threshold:.2f})")
else:
    right_try.warning(f"Sent to a person (< {threshold:.2f})")
probabilities = model.network.predict_proba(photo)[0]
right_try.bar_chart(pd.Series(probabilities, index=FASHION_LABELS, name="probability"), horizontal=True)

st.header("3️⃣ Is our number real? + what the AI got wrong")
st.markdown("""
- **Our test photos are not customers' photos.** They are centred, gray, 28 × 28 pixels, on a black background. A phone photo
  has a background, light and shadows. The network can then be **very sure and still wrong**, so the 97% only holds for photos
  like ours.
- **Most of the work for a person comes from tops.** At the 0.95 threshold, more than 9 of 10 coats and shirts go to a
  person, but fewer than 1 in 10 trousers, sandals or bags. The network mixes the tops up with each other.
- **The network is overconfident.** In the band "90-99% sure" it is right only about 90% of the time (see the table above).
  So its probability is not the same as the chance of being right.
- **Noise:** behind the 98% at the threshold 0.95 there are only ~1,200 automatic photos. One standard deviation is about
  0.4 points, so 97-98% is a range, not one exact number.
- **AI:** in the first version of `decide()` the AI compared the probability with the threshold directly. For a photo exactly
  at the threshold, the answer was "person" instead of "automatic". The reason: the network reads one photo alone and the
  same photo in the batch of `fit()` with a difference in the 7th decimal (float32). Our boundary test caught it, and we added
  a tolerance of 0.00001.
""")

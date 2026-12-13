"""Group 5 - Which clothes photos need a second look?"""
from pathlib import Path

import streamlit as st

from ml_base import FASHION_LABELS, load_fashion, load_network, show_image
from w03_group5_confidence_gate import ConfidenceGate                     # <- YOUR module and YOUR class

HERE = Path(__file__).resolve().parent                          # the folder groups_11_12/ - your .npz files are here

st.title("Which clothes photos need a second look?")
st.caption("Card 5 · Team: Yevhenii, Filip, Wiktor")


@st.cache_resource                                              # load + fit ONCE - not on every click
def get_model():
    _, X_test, _, y_test = load_fashion()
    network = load_network(HERE / "w03_group5_cnn.npz")       # <- YOUR network file(s)
    return ConfidenceGate(X_test, y_test, network).fit()            # <- your class + your arguments


model = get_model()

st.header("1️⃣ What we built")
st.markdown("""
We trained a CNN for 10 epochs on 8,000 clothing photos and used 2,000 more for validation.
On a separate set of 2,000 test photos, `ConfidenceGate.fit()` checks how often the CNN gets the label right.
For each photo, `decide()` takes the highest of ten probabilities. If it reaches the threshold,
the shop accepts the label. Otherwise a person checks the photo.
""")

st.header("2️⃣ Our answer to the board")
best = model.threshold_for()
if best is None:
    st.write("None of the tested thresholds reached 97% accuracy.")
    best = 0.99
else:
    st.write(f"We'd use {best:.0%} confidence. It's the lowest threshold we tested that reached 97% accuracy on automatic labels.")
daily = model.workload(best)
st.write(f"At {best:.0%} confidence, we expect {daily['to_person']} manual checks and "
         f"{daily['expected_mistakes']} wrong automatic labels per 1,000 photos.")
top = model.referrals(best).head(2)
st.write(f"Two kinds need the most checks in our test set. "
         f"We sent {top.iloc[0]} of 200 {top.index[0].lower()} photos and {top.iloc[1]} of 200 {top.index[1].lower()} photos to a person.")
n, confidence, accuracy = model.calibration()
st.write(f"How reliable is 90% confidence? For {n} photos with confidence from 87.5% up to but excluding 92.5%, "
         f"the CNN averaged {confidence:.1%} confidence and got {accuracy:.1%} right.")
st.subheader("Results on 2,000 test photos")
table = model.results_.reset_index()
table.columns = ["Min. confidence", "Automatic share", "Accuracy on automatic labels", "CNN accuracy on referred photos"]
st.table(table.style.format("{:.1%}"))
st.caption("Automatic share counts all photos that passed the threshold. The last column shows how often the CNN would have been right on the remaining photos. We did not measure human accuracy.")
st.pyplot(model.plot().figure)

st.header("🎛️ Try it yourself")
threshold = st.slider("Minimum confidence for an automatic label", 0.50, 0.99, float(best), 0.01)
st.caption("Estimates per 1,000 photos at the selected threshold. The table above stays fixed.")
counts = model.workload(threshold)
a, b, c = st.columns(3)
a.metric("Automatic labels", counts["automatic"])
b.metric("Manual checks", counts["to_person"])
c.metric("Wrong automatic labels", counts["expected_mistakes"])
number = st.slider("Test photo", 0, len(model.images) - 1, 0)
photo = model.images[number]
result = model.decide(photo, threshold)
left, right = st.columns([1, 2])
left.pyplot(show_image(photo, title=f"Actual kind: {FASHION_LABELS[model.labels[number]]}").figure)
right.write(f"CNN prediction: {result['kind']}")
right.write(f"Confidence: {result['probability']:.2%}")
right.write("Accept the label automatically" if result["decision"] == "automatic" else "Send to a person")

st.header("3️⃣ Is our number real? + what the AI got wrong")
st.markdown("""
- We picked the threshold on these test photos. We'd check it again on new customer photos, where lighting and backgrounds vary.
- **AI:** The first version used a Python loop for the hand check. We added the actual calculation so we could verify the result ourselves.
""")

"""Group 4 - Few photos: how long should it learn, and does Dropout help?"""
from pathlib import Path

import pandas as pd
import streamlit as st

from ml_base import load_fashion, load_network
from w03_group4_dropout_check import OverfitCheck

HERE = Path(__file__).resolve().parent                          # the folder groups_11_12/ - our .npz files are here

st.title("📉 Few photos: when does the network start to memorise?")
st.caption("Card 4 · Team: Łukasz, Alexandre, Dzmitry")


@st.cache_resource                                              # load + fit ONCE - not on every click
def get_model():
    _, X_test, _, y_test = load_fashion()
    networks = {"no dropout": load_network(HERE / "w03_group4_cnn.npz"),
                "dropout 0.5": load_network(HERE / "w03_group4_cnn_dropout.npz")}
    return OverfitCheck(X_test, y_test, networks).fit()


model = get_model()
results = model.results_

st.header("1️⃣ What we built")
st.markdown("""
`OverfitCheck(X_test, y_test, networks)` compares the learning curves of two CNNs (the CNN of Part 2),
both trained on only the **first 2,000 training photos** for **30 epochs** (400 of them used for validation):
one without Dropout and one with `Dropout(0.5)` before the Dense layer.
`.fit()` → best epoch, train / validation at the end, the gap and the test accuracy for each network ·
`.curves(name)` → the learning curve · `.at_epoch(name, epoch)` → train / validation / gap after that epoch · `.plot(name)`
""")

st.header("2️⃣ Our answer to the board")
no, drop = results.loc["no dropout"], results.loc["dropout 0.5"]
col1, col2, col3 = st.columns(3)
col1.metric("Test accuracy - dropout 0.5", f"{drop['test_accuracy']:.1%}",
            f"{(drop['test_accuracy'] - no['test_accuracy']) * 100:+.1f} points vs no dropout (noise ≈ 0.9)", delta_color="off")
col2.metric("Gap at the end - no dropout", f"{no['gap_at_end'] * 100:.1f} points")
col3.metric("Gap at the end - dropout 0.5", f"{drop['gap_at_end'] * 100:.1f} points")

left, right = st.columns(2)
left.pyplot(model.plot("no dropout").figure)
right.pyplot(model.plot("dropout 0.5").figure)
st.dataframe(results)
st.markdown(f"""
**When does it start to memorise?** Without Dropout the training accuracy keeps going up (85% after 10 epochs, 94% after 30),
but the validation accuracy stops growing after about **epoch 10** - it just jumps between 81% and 85%. From there the network mostly **memorises** the
1,600 training photos: the gap grows from 2 points (epoch 10) to **{no['gap_at_end'] * 100:.1f} points** at the end.
The "best epoch" {no['best_epoch']} is only 1 point (4 validation photos) above epoch 14, so it is noise - we would stop at **about 10-15 epochs**.

**Does Dropout help?** It stops the memorising: the gap at the end is only **{drop['gap_at_end'] * 100:.1f} points**.
But the test accuracy is only **{(drop['test_accuracy'] - no['test_accuracy']) * 100:+.1f} points** better - less than the noise
(about 0.9 points) - so with few photos Dropout stops the memorising, but it does not clearly make the network better.
""")


st.header("🎛️ Try it yourself")
epoch = st.slider("Stop after N epochs", 1, len(model.curves("no dropout")), 10)
rows = {name: model.at_epoch(name, epoch) for name in model.networks}
st.dataframe(pd.DataFrame(rows).T.rename(columns={"train": "training", "val": "validation", "gap": "gap (train - val)"}))
c1, c2 = st.columns(2)
for col, name in zip([c1, c2], model.networks):
    r = rows[name]
    col.metric(f"{name}: validation after {epoch} epochs", f"{r['val']:.1%}", f"gap {r['gap'] * 100:.1f} points",
               delta_color="off")

st.header("3️⃣ Is our number real? + what the AI got wrong")
st.markdown("""
- **The noise:** the validation part has only 400 photos (1 photo = 0.25 points), and on the 2,000 test photos one standard
  deviation of the accuracy is about 0.9 points. So a difference of 1-2 points between the two networks is close to the noise -
  the **gap** (memorising) is the clearer result. Also: one random seed only, and our photos are clean and centred,
  a customer's photo is not.
- **AI:** `np.argmax` counts from 0, but our epochs start at 1 - without `+ 1` the "best epoch" would be one too small and the
  dashed line would not match the curve. We checked it by hand against the table of `curves()`.
""")

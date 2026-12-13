"""Group 4 - Few photos: does Dropout stop memorising?"""
from pathlib import Path

import matplotlib.pyplot as plt
import streamlit as st

from ml_base import load_fashion, load_network
from w01_group4_dropout_check import OverfitCheck

HERE = Path(__file__).resolve().parent                          # the folder groups_11_12/ - our .npz files are here

st.title("📉 Few photos: how long should it learn - and does Dropout stop it memorising?")
st.caption("Card 4 · Team: Ege, Arda, Doruk")


@st.cache_resource                                              # load + fit ONCE - not on every click
def get_check():
    _, X_test, _, y_test = load_fashion()
    networks = {
        "no dropout": load_network(HERE / "w01_group4_cnn.npz"),
        "dropout 0.5": load_network(HERE / "w01_group4_cnn_dropout.npz"),
    }
    return OverfitCheck(X_test, y_test, networks).fit()


check = get_check()
res = check.results_
names = list(check.networks)
n_epochs = len(check.curves(names[0]))

st.header("1️⃣ What we built")
st.markdown(f"""
`OverfitCheck(X_test, y_test, networks)` compares the **learning curves** of two CNNs (2 × Conv2D + MaxPooling, Dense 64),
both trained on only **2,000 photos** for **{n_epochs} epochs** (the last 20% = 400 photos for validation):
one **without** Dropout, one **with Dropout 0.5** (a random half of the inputs of the Dense layer switched off in every training step).
`.curves(name)` → train / validation accuracy per epoch · `.fit()` → best epoch, gap at the end, accuracy on the
**{len(check.images):,} test photos** · `.at_epoch(name, epoch)` → train / validation / gap after that epoch · `.plot(name)` → the curve.
""")

st.header("2️⃣ Our answer to the board")
no, dr = res.loc["no dropout"], res.loc["dropout 0.5"]
col1, col2, col3 = st.columns(3)
col1.metric("Gap at the end with Dropout", f"{dr['gap_at_end']:.1%}",
            f"{(dr['gap_at_end'] - no['gap_at_end']) * 100:+.1f} pts vs {no['gap_at_end']:.1%} without", delta_color="inverse")
col2.metric("Test accuracy with Dropout", f"{dr['test_accuracy']:.1%}",
            f"{(dr['test_accuracy'] - no['test_accuracy']) * 100:+.1f} pts vs without")
col3.metric("Best epoch (validation)", f"{int(no['best_epoch'])} / {int(dr['best_epoch'])}", "without / with Dropout",
            delta_color="off")

fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), sharey=True)
for name, ax in zip(names, axes):
    check.plot(name, ax=ax)
fig.tight_layout()
st.pyplot(fig)

st.dataframe(res.style.format({c: "{:.3f}" for c in res.columns if c != "best_epoch"}))
st.markdown(f"""
**Without Dropout** the validation accuracy stops improving after about **{int(no['best_epoch'])} epochs**, but the training accuracy keeps
climbing to {no['train_at_end']:.1%}: the network starts to **memorise** the 1,600 training photos. At the end the gap is
**{no['gap_at_end'] * 100:.1f} points**. **With Dropout** the gap stays small (**{dr['gap_at_end'] * 100:.1f} points**) - it memorises much less.
But on the **test photos** both networks are practically the same ({no['test_accuracy']:.1%} vs {dr['test_accuracy']:.1%}):
Dropout stops the memorising, it does **not** (here) make the network better. **Advice:** with few photos, stop after
~{int(no['best_epoch'])} epochs - or use Dropout so a longer training does no harm.
""")

st.header("🎛️ Try it yourself")
epoch = st.slider("After how many epochs?", 1, n_epochs, int(no["best_epoch"]))
cols = st.columns(len(names))
for col, name in zip(cols, names):
    values = check.at_epoch(name, epoch)            # computed WITH our class
    col.subheader(name)
    col.metric("training accuracy", f"{values['train']:.1%}")
    col.metric("validation accuracy", f"{values['val']:.1%}")
    col.metric("gap (memorising)", f"{values['gap'] * 100:+.1f} pts")

st.header("3️⃣ Is our number real? + what the AI got wrong")
st.markdown(f"""
- **The test difference is noise:** {abs(dr['test_accuracy'] - no['test_accuracy']) * 100:.1f} points, while one standard deviation on
  2,000 test photos is about **0.9 points**. Another random start (seed) could easily reverse the order.
- **The best epoch is shaky:** the validation part has only 400 photos - **1 photo = 0.25 points** - so the curve wobbles and both networks
  reach their maximum ({no['val_at_best']:.1%}) at several epochs. "Epoch {int(no['best_epoch'])}" is a rough guide, not an exact number.
- Our photos are clean and centred, and we tried one seed and one dropout rate (0.5). A customer's photo looks different.
- **AI:** the AI's first page showed the best epoch as "14.0 / 20.0" (pandas stores the row as floats) and claimed "86-90%" accuracy - we fixed it with int() and checked the real number (86%).
""")

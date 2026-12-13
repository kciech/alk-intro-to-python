"""Home"""
from pathlib import Path

import streamlit as st

# ----- the instructor fills these in once, after creating the repository -----
REPO_URL = "https://github.com/kciech/alk-intro-to-python"       # <- the GitHub repository of this site
COURSE = "Introduction to Python and Machine Learning · ALK · 2026/27"

ROOT = Path(__file__).resolve().parent

st.title("🐍 Our class website")
st.caption(COURSE)

st.markdown(
    """
**Every page on this site was written in Python by the students of this course.**
No HTML, no JavaScript - each page is one `.py` file that uses the **Streamlit** library.
👈 **Pick a page in the menu on the left** (on a phone: the `>` at the top left).
"""
)

tab_cnn, tab_new, tab_old = st.tabs(["👕 Classes 11+12: networks that see", "🧠 Classes 9+10: tuning & neural networks",
                                     "🛒 Classes 7+8: machine learning for our shop"])

with tab_cnn:
    st.markdown(
        """
Our gift shop opens a **second-hand clothes corner**: customers send a photo, and a network should sort it into one of
10 kinds (T-shirt, trouser, pullover, dress, coat, sandal, shirt, sneaker, bag, ankle boot - the *Fashion-MNIST* photos).
Every group trained its own **Keras** network (a *convolutional* network, CNN) and answers one question of the board.
The networks run on this site **without** TensorFlow: a trained network is just numbers - the page multiplies them with NumPy.

| Card | The board's question | Method |
|---|---|---|
| 1 | Can a network sort the photos - which kinds does it mix up? | CNN, accuracy per kind, confusion table |
| 2 | Customers' photos are never centred - which network still works? | dense vs CNN, data augmentation |
| 3 | Can we trust it - where in the photo does it look? | occlusion maps, feature maps |
| 4 | Few photos: how long should it learn, does Dropout help? | learning curves, Dropout |
| 5 | Can it decide alone - and pass the unsure photos to a person? | softmax probabilities, a threshold |
| 6 | Which network is good enough - and cheapest for our server? | size vs accuracy vs speed |
"""
    )

with tab_new:
    st.markdown(
        """
The board of our gift shop has read about **neural networks** and asks: *are they better than our models from last week?
And can we make every model better by tuning its settings?* Six questions, one page each - try the models yourself.

| Card | The board's question | Method |
|---|---|---|
| 1 | Can a network read handwritten order numbers? | neural network (MLP) on 8×8 images |
| 2 | Can tuning make our return model better? | SVM, grid search, cross-validation |
| 3 | How long should a network learn? | learning curve, early stopping |
| 4 | Does a neural network forecast sales better? | neural network vs linear regression |
| 5 | Which model prices cars best - fairly compared? | k-fold cross-validation |
| 6 | More data or a bigger network? | learning curve over the training size |
"""
    )

with tab_old:
    st.markdown(
        """
The board of our shop (the Online Retail data, Dec 2010 - Dec 2011, plus the London weather) asked six questions.
Each group answered one of them with a statistical test or a machine-learning model **and** built a page.

| Card | The board's question | Method |
|---|---|---|
| 1 | Can we forecast tomorrow's sales - and does the weather help? | linear regression |
| 2 | Is the "rainy days sell more" effect real? | shuffle test, t-test |
| 3 | Which customers will come back? | logistic regression |
| 4 | What kinds of customers do we have? | k-means clustering |
| 5 | Do cheaper products sell more? | log-log regression |
| 6 | A consultant's model has a tiny error. Should we buy it? | overfitting, cross-validation |
"""
    )

cols = st.columns(6)
for i, (folder, label) in enumerate([("groups_11_12", "11+12"), ("groups_9_10", "9+10"), ("groups", "7+8")]):
    for j, cls in enumerate(["w01", "w03"]):
        pages = sorted((ROOT / folder).glob(f"{cls}_group*_page.py"))
        cols[2 * i + j].metric(f"Classes {label} · {cls}", f"{len(pages)} group pages")

st.divider()
with st.expander("🛠️ How is this website built? (for the students)"):
    st.markdown(
        f"""
- The code lives in a **GitHub repository**: [{REPO_URL}]({REPO_URL}).
- **Streamlit Community Cloud** (free) runs `app.py` from that repository. Every change on GitHub
  appears here after about a minute.
- `app.py` builds the menu: every file `groups_11_12/w01_groupN_page.py` (classes 11+12), `groups_9_10/w01_groupN_page.py`
  (classes 9+10) or `groups/w01_groupN_page.py` (classes 7+8) becomes a page - the same for `w03`.
- Each group adds **two files** to its project's folder: its module (the class) and its page
  (in classes 11+12 also its trained network(s): `.npz` files).
  On GitHub: **Fork** the repository first (or **Sync fork** if you have one) → in *your* fork open the folder →
  **Add file → Create new file** → paste → **Commit changes** → **Contribute → Open pull request**.
  The instructor merges it - and the page is online.
- The data (`data/`) and the helper module `ml_base.py` are shared by all pages. `ml_base.load_network()` runs a
  trained Keras network with NumPy only - the free server has no TensorFlow.
- 🔒 This website is **public**: first names only, no surnames, no e-mail addresses.
"""
    )

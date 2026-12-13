# 🐍 Class website - Introduction to Python and Machine Learning (ALK)

Every page of this website is a Python file written by the students of the course, using [Streamlit](https://docs.streamlit.io).

| File / folder | What it is |
|---|---|
| `app.py` | the menu - finds every `w01_groupN_page.py` / `w03_groupN_page.py` in `groups/` (classes 7+8), `groups_9_10/` (classes 9+10) and `groups_11_12/` (classes 11+12) by itself |
| `home.py` | the Home page |
| `ml_base.py` | data loaders (incl. the digits and the clothes photos), the `Analysis` / `ImageAnalysis` parent classes and `load_network()` (runs a trained Keras network with NumPy only), shared by all pages |
| `data/` | the data sets (Online Retail summaries + London weather, cars, Titanic, 12,000 Fashion-MNIST photos) |
| `groups/` | classes 7+8: **one module + one page per group** |
| `groups_9_10/` | classes 9+10: **one module + one page per group** |
| `groups_11_12/` | classes 11+12: **one module + one page + the trained network(s) (`.npz`) per group** |
| `requirements.txt` | the libraries the server installs |

**Run it on your laptop:** `pip install -r requirements.txt`, then `streamlit run app.py`.

**Add your group's page:** first **Fork** this repository (top right; already have a fork → *Sync fork → Update branch*). In **your fork** open
your project's folder (`groups_11_12/` for classes 11+12) → *Add file → Create new file* → name it `w01_groupN_<module>.py` (or `..._page.py`) →
paste your code → *Commit changes* (a network file `.npz`: *Add file → Upload files*). Then *Contribute → Open pull request*.
After the merge the page is online in about a minute.
(Don't use *Create new file* directly in this repository - GitHub's "Fork this repository" button there fails.)

🔒 The site is public: first names only.

*Data:* Online Retail - Chen, D. (2015), UCI Machine Learning Repository; weather - Open-Meteo historical archive;
Automobile - Schlimmer, J. (1987), UCI Machine Learning Repository; Titanic - via the seaborn example data sets;
handwritten digits - Alpaydin, E. & Kaynak, C. (1998), UCI Machine Learning Repository (the copy shipped with scikit-learn);
clothes photos - Xiao, H., Rasul, K. & Vollgraf, R. (2017), *Fashion-MNIST*, Zalando Research (MIT licence) - a random 12,000 of the 70,000.

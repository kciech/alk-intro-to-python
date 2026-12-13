%%writefile groups_9_10/w01_group0_page.py
"""Group 0 - <the board's question, short>"""
import streamlit as st

from ml_base import load_digits_table, load_customers, load_titanic, load_daily, load_cars, time_split, show_digit
from w01_group0_mymodule import MyAnalysis          # <- YOUR module and YOUR class

st.title("<emoji> <your card's question>")
st.caption("Card <N> · Team: <first names only>")


@st.cache_resource                                   # trained ONCE per value of `setting` - not on every click
def get_model(setting):
    return MyAnalysis(load_digits_table(), setting=setting).fit()     # <- your table + your arguments


setting = st.slider("<a setting of your class>", 1, 10, 1)            # optional: a widget that changes the model
model = get_model(setting)

st.header("1️⃣ What we built")
st.markdown("""
`MyAnalysis(data, ...)` - <one sentence: what it does>.
`.fit()` → <...> · `.my_method()` → <...>
""")

st.header("2️⃣ Our answer to the board")
col1, col2 = st.columns(2)
col1.metric("<the key number - on TEST data>", model.my_method())
col2.metric("<compared with: baseline / simple model / ...>", "<...>")
# st.pyplot(model.plot().figure)                    # a chart from your class (plot() returns an Axes)
st.markdown("<your answer in 1-2 sentences>")

st.header("🎛️ Try it yourself")
value = st.slider("<what the user chooses>", 1, 10, 4)       # min, max, start value
st.write("<result for the chosen value - computed WITH YOUR CLASS>", value)

st.header("3️⃣ Is our number real? + what the AI got wrong")
st.markdown("""
- <one reason the number might be misleading: train vs test, the noise of the folds, the seed, too little data, a baseline ...>
- **AI:** <one concrete moment when the AI's code was wrong or misleading>
""")

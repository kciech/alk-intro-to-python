"""Group 5 - Which model prices cars best, fairly compared?"""
import streamlit as st

from ml_base import load_cars
from w03_group5_model_arena import ModelArena

st.title("🏁 Which model prices cars best - fairly compared?")
st.caption("Card 5 · Team: Wiktor, Filip, Jan, Mikołaj")


@st.cache_resource                       # trained ONCE per (folds, scale_target) - not on every click
def get_arena(folds, scale_target=True):
    return ModelArena(load_cars(), folds=folds, scale_target=scale_target).fit()


folds = st.select_slider("Number of folds (k)", options=[3, 5, 10], value=5)
arena = get_arena(folds)

st.header("1️⃣ What we built")
st.markdown(f"""
`ModelArena(cars, features, folds)` puts **four models** in the same arena: the baseline (always the average price),
a linear regression, k-nearest neighbours (k = 5) and a neural network (32 neurons).
`.fit()` → every model is tested with **{folds}-fold cross-validation on the same folds**, so the comparison is fair:
each car is predicted once by a model that never saw it.
`.winner()` → the model with the lowest average error · `.clear_winner()` → is the win bigger than the noise of the folds?
`.predict(model, **car)` → the price of one car. Data: {arena.n_cars_} cars from 1985 (2 without horsepower dropped).
""")

st.header("2️⃣ Our answer to the board")
best, second = arena.results_.index[0], arena.results_.index[1]
col1, col2, col3 = st.columns(3)
col1.metric("Winner (lowest error)", best, f"MAE ${arena.results_.loc[best, 'mean_mae']:,}", delta_color="off")
col2.metric("Runner-up", second, f"MAE ${arena.results_.loc[second, 'mean_mae']:,}", delta_color="off")
col3.metric("Clear win?", "yes" if arena.clear_winner() else "no - within the noise")

left, right = st.columns([1, 1])
left.dataframe(arena.results_.rename(columns={"mean_mae": "mean error (USD)", "std_mae": "± std over folds"}))
right.pyplot(arena.plot().figure)
st.markdown(f"""
Every real model beats the baseline by far (about \\$5,900 → \\$2,000 average error).
**{best}** has the lowest error, but the gap to **{second}** is smaller than how much the error jumps from fold to fold,
so the win is **not clear**. Our advice: use k-nearest neighbours or the neural network, never the baseline,
and don't pay extra for the neural network - on 199 cars it does not beat a simple model.
""")
with st.expander("The error of every model in every fold"):
    st.dataframe(arena.scores_.round().astype(int))
    st.caption("The ranking changes from fold to fold - that is the noise the 'clear win?' question is about.")

st.header("🎛️ Try it yourself: price a car")
model_name = st.selectbox("Model", list(ModelArena.MODEL_NAMES), index=2)
c1, c2, c3 = st.columns(3)
car = {
    "horsepower": c1.slider("Horsepower", 48, 262, 95),               # min, max, start = the median car
    "engine-size": c1.slider("Engine size (cubic inches)", 61, 326, 120),
    "curb-weight": c2.slider("Curb weight (lbs)", 1488, 4066, 2414),
    "city-mpg": c2.slider("City mpg", 13, 49, 24),
    "width": c3.slider("Width (inches)", 60.3, 72.0, 65.5),
}
price = arena.predict(model_name, **car)
c3.metric(f"Price from {model_name}", f"${price:,}")
st.caption("All four models for this car: " +
           " · ".join(f"{m}: ${arena.predict(m, **car):,}" for m in ModelArena.MODEL_NAMES))

st.header("3️⃣ Is our number real? + what the AI got wrong")
no_scaling = get_arena(folds, scale_target=False).results_.loc["neural_net", "mean_mae"]
st.markdown(f"""
- **The noise of the folds:** with only ~40 cars per fold, the error of one model moves by ±\\$400 between folds.
  That is bigger than the gap between the winner and the runner-up - change k above and watch the numbers move.
- **Old, small data:** 199 cars from 1985. Prices and cars today are different, and expensive cars are rare,
  so the models are least reliable exactly where a mistake costs most.
- **Scaling matters for the network:** without `TransformedTargetRegressor` (prices in the thousands)
  the network's error is **\\${no_scaling:,}** - worse than the baseline. It never learns to output numbers that big.
- **AI:** <one concrete moment when the AI's code was wrong or misleading>
""")

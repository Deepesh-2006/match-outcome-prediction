import streamlit as st
import pickle
import numpy as np

# ── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(page_title="Match Outcome Predictor", page_icon="🏏")

# ── Load Model ────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    with open("model.pkl", "rb") as f:
        return pickle.load(f)

try:
    model = load_model()
except FileNotFoundError:
    st.error("❌ model.pkl not found. Please run `python model.py` first.")
    st.stop()

# ── UI ────────────────────────────────────────────────────────────────────────
st.title("🏏 Match Outcome Predictor")
st.markdown("Enter the current match situation and the model will predict the outcome.")
st.divider()

col1, col2 = st.columns(2)

with col1:
    team1_score     = st.number_input("Team 1 Score",       min_value=0,   max_value=500, value=130)
    team2_score     = st.number_input("Team 2 Score",       min_value=0,   max_value=500, value=110)
    overs_completed = st.number_input("Overs Completed",    min_value=0,   max_value=50,  value=15)

with col2:
    wickets_lost    = st.number_input("Wickets Lost",       min_value=0,   max_value=10,  value=4)
    target          = st.number_input("Target (runs)",      min_value=0,   max_value=500, value=160)

st.divider()

# ── Predict ───────────────────────────────────────────────────────────────────
if st.button("🔮 Predict Outcome", use_container_width=True):
    features = np.array([[team1_score, team2_score, overs_completed, wickets_lost, target]])
    prediction   = model.predict(features)[0]
    probability  = model.predict_proba(features)[0]

    win_prob  = probability[1] * 100
    lose_prob = probability[0] * 100

    st.subheader("Prediction")

    if prediction == 1:
        st.success(f"✅ Team 1 is likely to **WIN**")
    else:
        st.error(f"❌ Team 1 is likely to **LOSE**")

    st.markdown("#### Win Probability Breakdown")
    col_a, col_b = st.columns(2)
    col_a.metric("Team 1 Wins",  f"{win_prob:.1f}%")
    col_b.metric("Team 1 Loses", f"{lose_prob:.1f}%")

    st.progress(int(win_prob))

st.markdown("---")
st.caption("Built with Scikit-Learn + Streamlit  •  Deepesh M")

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="PARC AI | Machine Health", page_icon="⚙️", layout="wide")

st.markdown("""
<style>
.block-container {max-width: 1100px; padding-top: 3rem;}
.hero {background: linear-gradient(135deg, #0f2742, #1d5c8f); color: white;
       padding: 2rem; border-radius: 16px; margin-bottom: 1.5rem;}
.hero h1 {color: white; margin: 0; padding: 0; font-size: 2.2rem;}
.hero p {margin: .5rem 0 0; opacity: .85;}
.result {border-radius: 14px; padding: 1.5rem; margin-top: 1rem;
         border: 1px solid; border-left-width: 8px;}
.score {font-size: 3rem; font-weight: 700; line-height: 1.2;}
.track {position: relative; height: 12px; border-radius: 6px;
        background: rgba(128,128,128,.25); margin: 1rem 0 .5rem;}
.fill {height: 100%; border-radius: 6px;}
.mark {position: absolute; top: -4px; width: 3px; height: 20px; background: gray;}
</style>
<div class="hero">
  <h1>⚙️ PARC AI</h1>
  <p>Predictive maintenance: check a machine's failure risk from its readings.</p>
</div>
""", unsafe_allow_html=True)


@st.cache_resource
def load():
    return joblib.load("parc_model.joblib")


saved = load()
model, threshold = saved["model"], saved["threshold"]

predict_tab, about_tab = st.tabs(["Health check", "About the model"])

with predict_tab:
    left, right = st.columns(2, gap="large")
    with left, st.container(border=True):
        st.markdown("#### Machine and temperature")
        kind = st.selectbox("Machine type", ["L", "M", "H"], index=1)
        air = st.slider("Air temperature (K)", 295.3, 304.5, 300.0, 0.1)
        process = st.slider("Process temperature (K)", 305.7, 313.8, 310.0, 0.1)
    with right, st.container(border=True):
        st.markdown("#### Operation")
        speed = st.slider("Rotational speed (rpm)", 1168, 2886, 1500)
        torque = st.slider("Torque (Nm)", 3.8, 76.6, 40.0, 0.1)
        wear = st.slider("Tool wear (min)", 0, 253, 108)

    if st.button("Analyse machine", type="primary", use_container_width=True):
        data = pd.DataFrame([{
            "Type": kind, "Air temperature": air, "Process temperature": process,
            "Rotational speed": speed, "Torque": torque, "Tool wear": wear,
        }])
        score = float(model.predict_proba(data)[0][1])
        if score >= threshold:
            color, title = "#dc2626", "Elevated risk"
            advice = "Arrange an engineering inspection."
        else:
            color, title = "#16a34a", "Below alert level"
            advice = "Continue routine monitoring."

        st.markdown(f"""
<div class="result" style="border-color:{color}">
  <h3 style="color:{color}">{title}</h3>
  <div class="score">{score:.2f}</div>
  <div>Risk score from 0 to 1. Alert level: {threshold:.2f}</div>
  <div class="track">
    <div class="fill" style="width:{score*100}%; background:{color}"></div>
    <div class="mark" style="left:{threshold*100}%"></div>
  </div>
  <b>Recommended action:</b> {advice}
</div>
""", unsafe_allow_html=True)

with about_tab:
    a, b, c = st.columns(3)
    a.metric("Failures caught", "84%")
    b.metric("Correct alerts", "50%")
    c.metric("ROC AUC", "0.97")
    st.write("Random Forest model trained on the UCI AI4I 2020 dataset "
             "(10,000 synthetic records). Figures are from held-out test data.")
    st.caption("Learning project. Not a certified safety system.")

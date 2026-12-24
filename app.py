import joblib
import pandas as pd
import streamlit as st


@st.cache_resource
def load():
    return joblib.load("parc_model.joblib")


saved = load()
model, threshold = saved["model"], saved["threshold"]

st.title("PARC AI - Predictive Maintenance")
st.caption("Experimental model trained on synthetic data. Not a safety system.")

data = pd.DataFrame([{
    "Type": st.selectbox("Machine type", ["L", "M", "H"], index=1),
    "Air temperature": st.slider("Air temperature (K)", 295.3, 304.5, 300.0, 0.1),
    "Process temperature": st.slider("Process temperature (K)", 305.7, 313.8, 310.0, 0.1),
    "Rotational speed": st.slider("Rotational speed (rpm)", 1168, 2886, 1500),
    "Torque": st.slider("Torque (Nm)", 3.8, 76.6, 40.0, 0.1),
    "Tool wear": st.slider("Tool wear (min)", 0, 253, 108),
}])

if st.button("Predict machine health"):
    score = model.predict_proba(data)[0][1]
    st.metric("Risk score (0 to 1)", f"{score:.2f}")
    if score >= threshold:
        st.error("Elevated risk: arrange an engineering inspection.")
    else:
        st.success("Below alert threshold: continue routine monitoring.")

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="PARC AI", page_icon="⚙️", layout="wide")


@st.cache_resource
def load():
    return joblib.load("parc_model.joblib")


saved = load()
model, threshold = saved["model"], saved["threshold"]

with st.sidebar:
    st.header("About the model")
    st.write("Random Forest trained on the synthetic UCI AI4I 2020 dataset.")
    st.metric("Failures caught (test)", "84%")
    st.metric("Correct alerts (test)", "50%")
    st.caption("Learning project. Not a certified safety system.")

st.title("⚙️ PARC AI")
st.subheader("Predictive Maintenance Dashboard")
st.write("Enter the machine readings, then check its health.")

left, right = st.columns(2)

with left:
    with st.container(border=True):
        st.markdown("**Machine and temperature**")
        kind = st.selectbox("Machine type", ["L", "M", "H"], index=1)
        air = st.slider("Air temperature (K)", 295.3, 304.5, 300.0, 0.1)
        process = st.slider("Process temperature (K)", 305.7, 313.8, 310.0, 0.1)

with right:
    with st.container(border=True):
        st.markdown("**Operation**")
        speed = st.slider("Rotational speed (rpm)", 1168, 2886, 1500)
        torque = st.slider("Torque (Nm)", 3.8, 76.6, 40.0, 0.1)
        wear = st.slider("Tool wear (min)", 0, 253, 108)

if st.button("Check machine health", type="primary", use_container_width=True):
    data = pd.DataFrame([{
        "Type": kind,
        "Air temperature": air,
        "Process temperature": process,
        "Rotational speed": speed,
        "Torque": torque,
        "Tool wear": wear,
    }])
    score = float(model.predict_proba(data)[0][1])

    with st.container(border=True):
        a, b = st.columns(2)
        a.metric("Risk score (0 to 1)", f"{score:.2f}")
        b.metric("Alert level", f"{threshold:.2f}")
        st.progress(score)
        if score >= threshold:
            st.error("🔴 Elevated risk: arrange an engineering inspection.")
        else:
            st.success("🟢 Below alert level: continue routine monitoring.")

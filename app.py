import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="PARC AI", page_icon="⚙️", layout="wide")


@st.cache_resource
def load():
    return joblib.load("parc_model.joblib")


saved = load()
model, threshold = saved["model"], saved["threshold"]

NORMAL = {"kind": "M", "air": 26.9, "process": 36.9,
          "speed": 1500, "torque": 40.0, "wear": 108}
RISKY = {**NORMAL, "torque": 65.2, "wear": 222}

for key, value in NORMAL.items():
    st.session_state.setdefault(key, value)
st.session_state.setdefault("history", [])


def fill(values):
    st.session_state.update(values)


st.title("⚙️ PARC AI: Machine Health Check")
st.info("1. Type the readings (or pick an example).  "
        "2. Press **Check machine**.  3. Read the result.")

a, b = st.columns(2)
a.button("Try a normal machine", on_click=fill, args=(NORMAL,), width="stretch")
b.button("Try a risky machine", on_click=fill, args=(RISKY,), width="stretch")

left, right = st.columns(2)
names = {"L": "Low", "M": "Medium", "H": "High"}

with left, st.container(border=True):
    st.selectbox("Product quality type", list(names), key="kind",
                 format_func=names.get)
    st.number_input("Room air temperature (°C): 22.2 to 31.3",
                    22.2, 31.3, step=0.5, format="%.1f", key="air")
    st.number_input("Process temperature (°C): 32.6 to 40.6",
                    32.6, 40.6, step=0.5, format="%.1f", key="process")

with right, st.container(border=True):
    st.number_input("Speed (rpm): 1168 to 2886", 1168, 2886, step=50,
                    key="speed",
                    help="How many times the machine turns each minute")
    st.number_input("Torque (Nm): 3.8 to 76.6", 3.8, 76.6, step=1.0,
                    format="%.1f", key="torque",
                    help="Twisting force on the machine")
    st.number_input("Tool wear (minutes): 0 to 253", 0, 253, step=5,
                    key="wear",
                    help="How long the tool has been used")

if st.button("Check machine", type="primary", width="stretch"):
    s = st.session_state
    data = pd.DataFrame([{
        "Type": s.kind,
        "Air temperature": s.air + 273.15,
        "Process temperature": s.process + 273.15,
        "Rotational speed": s.speed,
        "Torque": s.torque,
        "Tool wear": s.wear,
    }])
    score = float(model.predict_proba(data)[0][1])
    risky = score >= threshold

    if risky:
        st.error("🔴 **Warning: this machine may fail.** Get it inspected.")
    else:
        st.success("🟢 **No alert.** Continue normal checks.")

    st.metric("Risk score (0 to 1)", f"{score:.2f}",
              help=f"A warning appears at {threshold:.2f} or higher")
    st.progress(score)

    signs = []
    if s.torque >= 50:
        signs.append("Torque is high")
    if s.wear >= 144:
        signs.append("The tool is heavily used")
    if s.air >= 27.7:
        signs.append("Air temperature is high")
    if signs:
        st.warning("Readings to look at: " + ", ".join(signs))
        st.caption("Simple comparison with dataset averages, "
                   "not the model's own reasoning.")

    s.history.append({
        "Quality": names[s.kind], "Air °C": s.air, "Process °C": s.process,
        "Speed": s.speed, "Torque": s.torque, "Wear": s.wear,
        "Score": round(score, 2), "Result": "Warning" if risky else "No alert",
    })

if st.session_state.history:
    st.subheader("Your checks")
    table = pd.DataFrame(st.session_state.history)
    st.dataframe(table, hide_index=True)
    st.download_button("Download results", table.to_csv(index=False),
                       "machine_checks.csv", "text/csv")

with st.expander("About this app"):
    st.write("A learning project trained on synthetic data (UCI AI4I 2020). "
             "In testing it caught 84% of failures, and half of its warnings "
             "were false alarms. Do not use it for real safety decisions.")

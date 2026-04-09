import streamlit as st
import pandas as pd
import joblib
import google.generativeai as genai
import os

# -------------------- PAGE CONFIG --------------------
st.set_page_config(page_title="AI Cyber Incident Response", layout="wide")

# -------------------- UI STYLE --------------------
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #0f2027, #203a43, #2c5364);
    color: white;
}
.title {
    font-size:40px !important;
    font-weight:700;
    color:#00e6ff;
}
</style>
""", unsafe_allow_html=True)

# -------------------- LOAD MODEL + ENCODERS --------------------
model = joblib.load("isolation_model.pkl")
protocol_encoder = joblib.load("protocol_encoder.pkl")
action_encoder = joblib.load("action_encoder.pkl")
logtype_encoder = joblib.load("logtype_encoder.pkl")

# -------------------- GEMINI SETUP --------------------
genai.configure(api_key="AIzaSyDr0-gCmwORya18RIEfBS_fyrEkaMgDyzE")
llm = genai.GenerativeModel("gemini-2.5-flash")

# -------------------- SAFE ENCODING --------------------
def safe_encode(series, encoder):
    known = set(encoder.classes_)
    series = series.apply(lambda x: x if x in known else encoder.classes_[0])
    return encoder.transform(series)

# -------------------- HIGHLIGHT ANOMALY --------------------
def highlight_anomaly(row):
    if row['anomaly'] == -1:
        return ['background-color:#ff4b4b'] * len(row)
    return [''] * len(row)

# -------------------- TITLE --------------------
st.markdown("<div class='title'>🔐 Al Agent for Cyber Incident Response in Banking</div>", unsafe_allow_html=True)
# st.write("Upload logs → ML detects anomaly → Gemini explains incident.")

# -------------------- FILE UPLOAD --------------------
uploaded_file = st.file_uploader("Upload CSV Log", type=["csv"])

if uploaded_file:

    df = pd.read_csv(uploaded_file)

    # SHOW INPUT
    st.subheader("📊 Input Logs")
    st.dataframe(df)

    # ENCODE
    df['protocol'] = safe_encode(df['protocol'], protocol_encoder)
    df['action'] = safe_encode(df['action'], action_encoder)
    df['log_type'] = safe_encode(df['log_type'], logtype_encoder)

    features = df[['bytes_transferred','protocol','action','log_type']]

    # MODEL PREDICTION
    predictions = model.predict(features)
    df['anomaly'] = predictions

    # REVERSE ENCODE FOR DISPLAY
    df_display = df.copy()
    df_display['protocol'] = protocol_encoder.inverse_transform(df['protocol'])
    df_display['action'] = action_encoder.inverse_transform(df['action'])
    df_display['log_type'] = logtype_encoder.inverse_transform(df['log_type'])

    # RULE-BASED OVERRIDE (domain intelligence)
    df.loc[
        (df_display['protocol'] == 'FTP') |
        (df_display['protocol'] == 'SSH'),
        'anomaly'
    ] = -1

    df_display['anomaly'] = df['anomaly']

    # SHOW DETECTION RESULTS
    st.subheader("🧠 Detection Results")
    st.dataframe(df_display.style.apply(highlight_anomaly, axis=1))

    anomalies = df_display[df_display['anomaly'] == -1]

    # -------------------- GEMINI ANALYSIS --------------------
    if len(anomalies) > 0:

        st.error("⚠️ Anomaly Detected")

        sample_log = anomalies.iloc[0].to_dict()

        prompt = f"""
You are a cybersecurity analyst.

Explain this anomaly in a clear and moderate-length way.

Format strictly like this:

Incident:
(1–2 lines)

Risk Level:
(Low / Medium / High + reason)

Why Suspicious:
(2–3 lines)

Recommended Actions:
• Action 1
• Action 2
• Action 3
• Action 4

Keep explanation simple and readable.

Log:
{sample_log}
"""

        response = llm.generate_content(prompt)
        text = response.text

        st.subheader("🤖 AI Incident Analysis")

        # -------------------- PARSE RESPONSE --------------------
        incident = ""
        risk = ""
        reason = ""
        actions = []

        lines = text.split("\n")

        current_section = None

        for line in lines:
            line = line.strip()

            if line.startswith("Incident"):
                current_section = "incident"
                continue
            elif line.startswith("Risk Level"):
                current_section = "risk"
                continue
            elif line.startswith("Why Suspicious"):
                current_section = "reason"
                continue
            elif line.startswith("Recommended Actions"):
                current_section = "actions"
                continue

            if current_section == "incident":
                incident += line + " "

            elif current_section == "risk":
                risk += line + " "

            elif current_section == "reason":
                reason += line + " "

            elif current_section == "actions":
                if line.startswith("•") or line.startswith("-"):
                    actions.append(line.replace("•","").replace("-","").strip())

        # -------------------- DISPLAY STRUCTURED UI --------------------

        st.markdown("### 🧠 INCIDENT")
        st.info(incident)

        risk_lower = risk.lower()
        if "high" in risk_lower:
            st.error(f"🔴 RISK LEVEL: {risk}")
        elif "medium" in risk_lower:
            st.warning(f"🟠 RISK LEVEL: {risk}")
        else:
            st.success(f"🟢 RISK LEVEL: {risk}")

        st.markdown("### 📌 WHY SUSPICIOUS")
        st.write(reason)

        st.markdown("### ⚡ RECOMMENDED ACTIONS")

        for act in actions:
            st.checkbox(act)

    else:
        st.success("No anomaly detected.")

"""
==========================================================
 MACHINE HEALTH PREDICTOR - Streamlit Web App (Frontend)
==========================================================
A simple interactive web interface for the Machine Health
Predictor model. Users can adjust sensor value sliders and
instantly see whether the model predicts FAILURE or NO
FAILURE, along with the model's confidence.

IMPORTANT: Run 'machine_health_predictor.py' FIRST at least
once. That script trains the model and saves it as
'model.pkl', 'label_encoder.pkl', and 'feature_cols.pkl' -
this app just loads those saved files, it does not retrain.

Requirements:
    pip install streamlit pandas numpy scikit-learn joblib

How to run:
    streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
from dotenv import load_dotenv
from google import genai

# Load API key from a local .env file (see README for setup instructions)
load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

# ----------------------------------------------------------
# PAGE CONFIG (must be the first Streamlit command)
# ----------------------------------------------------------
st.set_page_config(
    page_title="Machine Health Predictor",
    page_icon="⚙️",
    layout="centered"
)

# ----------------------------------------------------------
# LOAD TRAINED MODEL (saved earlier by machine_health_predictor.py)
# ----------------------------------------------------------
MODEL_PATH = "model.pkl"
ENCODER_PATH = "label_encoder.pkl"
FEATURES_PATH = "feature_cols.pkl"

missing_files = [p for p in [MODEL_PATH, ENCODER_PATH, FEATURES_PATH] if not os.path.exists(p)]

if missing_files:
    st.error(
        "Model files not found: "
        + ", ".join(missing_files)
        + "\n\nPlease run `python machine_health_predictor.py` first "
        "in this same folder to train and save the model, then "
        "restart this app."
    )
    st.stop()

model = joblib.load(MODEL_PATH)
label_encoder = joblib.load(ENCODER_PATH)
feature_cols = joblib.load(FEATURES_PATH)

# ----------------------------------------------------------
# SESSION STATE - keeps prediction result + chat history alive
# across reruns (Streamlit reruns the whole script on every
# interaction, so without this, the prediction would vanish
# the moment you type a chat message)
# ----------------------------------------------------------
if "prediction_result" not in st.session_state:
    st.session_state.prediction_result = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []


# ----------------------------------------------------------
# GEMINI AI FUNCTION - Generates a maintenance recommendation
# ----------------------------------------------------------
def get_ai_recommendation(sensor_values, prediction_label, confidence):
    """
    Sends the sensor readings and prediction result to Gemini,
    and asks it to explain WHY the machine might fail (or not)
    and WHAT maintenance action to take - in plain English.
    """
    if not GEMINI_API_KEY:
        return (
            "⚠️ No Gemini API key found. Add GEMINI_API_KEY to your "
            "'.env' file to enable AI-generated recommendations."
        )

    prompt = f"""
You are an industrial maintenance expert. Based on the following
machine sensor readings and an ML model's prediction, write a short,
practical explanation (3-4 sentences max) for a maintenance engineer.

Sensor Readings:
- Machine Type: {sensor_values['Machine_Type']}
- Temperature: {sensor_values['Temperature_C']} °C
- Vibration: {sensor_values['Vibration_mm_s']} mm/s
- Rotational Speed: {sensor_values['Rotational_Speed_RPM']} RPM
- Pressure: {sensor_values['Pressure_PSI']} PSI
- Tool Wear: {sensor_values['Tool_Wear_min']} minutes

Model Prediction: {prediction_label} (confidence: {confidence:.1f}%)

Explain which sensor readings likely drove this prediction, and give
one clear, actionable maintenance recommendation. Keep it concise and
avoid generic filler.
"""

    try:
        client = genai.Client(api_key=GEMINI_API_KEY)
        response = client.models.generate_content(
            model="gemini-flash-latest",
            contents=prompt,
        )
        return response.text
    except Exception as e:
        return f"⚠️ Could not get AI recommendation: {e}"


def ask_gemini_question(question, sensor_values, prediction_label, confidence, chat_history):
    """
    Lets the user ask a free-form follow-up question (in plain English)
    about the current prediction. Sends the sensor context + prediction
    + prior chat turns so Gemini can answer conversationally.
    """
    if not GEMINI_API_KEY:
        return (
            "⚠️ No Gemini API key found. Add GEMINI_API_KEY to your "
            "'.env' file to enable the AI chat assistant."
        )

    # Build a short history string so the model has conversational context
    history_text = ""
    for turn in chat_history[-6:]:  # keep last few turns to stay concise
        role = "User" if turn["role"] == "user" else "Assistant"
        history_text += f"{role}: {turn['content']}\n"

    prompt = f"""
You are an AI assistant embedded in a Machine Health Predictor app.
A machine learning model (Random Forest) just made this prediction:

Sensor Readings:
- Machine Type: {sensor_values['Machine_Type']}
- Temperature: {sensor_values['Temperature_C']} °C
- Vibration: {sensor_values['Vibration_mm_s']} mm/s
- Rotational Speed: {sensor_values['Rotational_Speed_RPM']} RPM
- Pressure: {sensor_values['Pressure_PSI']} PSI
- Tool Wear: {sensor_values['Tool_Wear_min']} minutes

Model Prediction: {prediction_label} (confidence: {confidence:.1f}%)

Conversation so far:
{history_text}

The user now asks: "{question}"

Answer in plain, simple English (2-4 sentences). Only use the sensor
data and prediction above - do not invent readings that weren't given.
If the question is unrelated to this machine's health, politely say
you can only answer questions about this prediction.
"""

    try:
        client = genai.Client(api_key=GEMINI_API_KEY)
        response = client.models.generate_content(
            model="gemini-flash-latest",
            contents=prompt,
        )
        return response.text
    except Exception as e:
        return f"⚠️ Could not get a response: {e}"

# ----------------------------------------------------------
# HEADER
# ----------------------------------------------------------
st.title("⚙️ Machine Health Predictor")
st.markdown(
    "Predict whether an industrial machine is likely to **fail** "
    "based on live sensor readings — temperature, vibration, "
    "rotational speed, pressure, and tool wear."
)
st.divider()

# ----------------------------------------------------------
# SIDEBAR - MODEL INFO (collapsible, click to expand)
# ----------------------------------------------------------
with st.sidebar:
    with st.expander("ℹ️ About this model", expanded=False):
        st.write("**Algorithm:** Random Forest Classifier")
        st.write("**Task:** Binary Classification (Failure / No Failure)")
        st.write("**Features used:**")
        for f in feature_cols:
            st.write(f"- {f}")

# ----------------------------------------------------------
# INPUT WIDGETS - USER ENTERS SENSOR VALUES
# ----------------------------------------------------------
st.subheader("🔧 Enter Sensor Readings")

# The model was trained on abstract machine-type categories
# (High / Medium / Low duty). To make this relatable for a
# non-technical audience, we group several everyday machines
# under each duty tier and map back to the category the model
# actually understands.
MACHINE_TYPE_DISPLAY_MAP = {
    # High duty
    "🚗 Car Engine": "High",
    "🏭 Factory Conveyor Motor": "High",
    "✈️ Airplane Engine": "High",
    # Medium duty
    "❄️ AC Compressor": "Medium",
    "🌀 Ceiling Fan Motor": "Medium",
    "🚰 Water Pump": "Medium",
    # Low duty
    "🧺 Washing Machine Motor": "Low",
    "🧊 Refrigerator Compressor": "Low",
    "🏃 Treadmill Motor": "Low",
}

# ----------------------------------------------------------
# PRESET EXAMPLES - one click loads realistic sample readings,
# so a non-technical user doesn't have to guess what "normal"
# sensor values even look like.
# ----------------------------------------------------------
PRESETS = {
    "healthy": {
        "temperature": 70.0, "vibration": 1.0, "rotational_speed": 1500,
        "pressure": 100.0, "tool_wear": 20.0,
    },
    "warning": {
        "temperature": 90.0, "vibration": 3.5, "rotational_speed": 1550,
        "pressure": 95.0, "tool_wear": 120.0,
    },
    "critical": {
        "temperature": 105.0, "vibration": 6.0, "rotational_speed": 1650,
        "pressure": 80.0, "tool_wear": 220.0,
    },
}

st.write("**Not sure where to start? Pick a scenario below:**")
preset_col1, preset_col2, preset_col3 = st.columns(3)

with preset_col1:
    if st.button("🟢 Healthy", use_container_width=True):
        for k, v in PRESETS["healthy"].items():
            st.session_state[k] = v
with preset_col2:
    if st.button("🟡 Needs Attention", use_container_width=True):
        for k, v in PRESETS["warning"].items():
            st.session_state[k] = v
with preset_col3:
    if st.button("🔴 Critical", use_container_width=True):
        for k, v in PRESETS["critical"].items():
            st.session_state[k] = v


# ----------------------------------------------------------
# HELPER FUNCTIONS - turn raw numbers into a plain-English tag
# ----------------------------------------------------------
def temperature_tag(v):
    if v < 80:
        return "🟢 Cool & Normal"
    elif v < 95:
        return "🟡 Running Warm"
    else:
        return "🔴 Running Hot"


def vibration_tag(v):
    if v < 2.0:
        return "🟢 Calm & Steady"
    elif v < 4.0:
        return "🟡 Noticeably Shaky"
    else:
        return "🔴 Shaking Heavily"


def pressure_tag(v):
    if 90 <= v <= 110:
        return "🟢 Normal Range"
    elif 75 <= v < 90 or 110 < v <= 125:
        return "🟡 Slightly Off"
    else:
        return "🔴 Way Off Normal"


def tool_wear_tag(v):
    if v < 60:
        return "🟢 Fresh / Lightly Used"
    elif v < 150:
        return "🟡 Moderately Worn"
    else:
        return "🔴 Heavily Worn"


col1, col2 = st.columns(2)

with col1:
    machine_type_display = st.selectbox(
        "What kind of machine is this?",
        options=list(MACHINE_TYPE_DISPLAY_MAP.keys()),
        help="Pick the everyday machine this is most similar to."
    )
    machine_type = MACHINE_TYPE_DISPLAY_MAP[machine_type_display]

    temperature = st.slider(
        "Temperature (°C)", min_value=40.0, max_value=120.0,
        value=75.0, step=0.5, key="temperature"
    )
    st.caption(temperature_tag(temperature))

    vibration = st.slider(
        "Vibration (mm/s)", min_value=0.0, max_value=8.0,
        value=2.5, step=0.1, key="vibration"
    )
    st.caption(vibration_tag(vibration))

with col2:
    rotational_speed = st.slider(
        "Rotational Speed (RPM)", min_value=800, max_value=2500,
        value=1500, step=10, key="rotational_speed"
    )
    pressure = st.slider(
        "Pressure (PSI)", min_value=50.0, max_value=160.0,
        value=100.0, step=0.5, key="pressure"
    )
    st.caption(pressure_tag(pressure))

    tool_wear = st.slider(
        "Tool Wear (minutes)", min_value=0.0, max_value=250.0,
        value=50.0, step=1.0, key="tool_wear"
    )
    st.caption(tool_wear_tag(tool_wear))

st.divider()

# ----------------------------------------------------------
# PREDICT BUTTON
# ----------------------------------------------------------
if st.button("🔍 Predict Machine Health", use_container_width=True):

    # Encode machine type the same way it was encoded during training
    machine_type_encoded = label_encoder.transform([machine_type])[0]

    # Build a single-row dataframe matching the exact column order
    # the model was trained on (feature_cols)
    input_data = pd.DataFrame([{
        "Machine_Type_Encoded": machine_type_encoded,
        "Temperature_C": temperature,
        "Vibration_mm_s": vibration,
        "Rotational_Speed_RPM": rotational_speed,
        "Pressure_PSI": pressure,
        "Tool_Wear_min": tool_wear,
    }])[feature_cols]

    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0]

    prediction_label = "Failure" if prediction == 1 else "No Failure"
    confidence_pct = probability[1] * 100 if prediction == 1 else probability[0] * 100

    # Strip the emoji for a clean text label to send to the AI advisor
    machine_type_label = machine_type_display.split(" ", 1)[1]

    sensor_values = {
        "Machine_Type": machine_type_label,
        "Temperature_C": temperature,
        "Vibration_mm_s": vibration,
        "Rotational_Speed_RPM": rotational_speed,
        "Pressure_PSI": pressure,
        "Tool_Wear_min": tool_wear,
    }

    # Generate the AI recommendation ONCE here (not on every rerun) so
    # asking chat questions later doesn't repeatedly re-call the API
    with st.spinner("Analyzing sensor readings..."):
        ai_response = get_ai_recommendation(sensor_values, prediction_label, confidence_pct)

    # Save everything needed to session_state so it survives reruns
    # (e.g. when the user later types a chat message below)
    st.session_state.prediction_result = {
        "sensor_values": sensor_values,
        "prediction": prediction,
        "prediction_label": prediction_label,
        "confidence_pct": confidence_pct,
        "probability": probability,
        "ai_response": ai_response,
    }
    # Starting a new prediction clears any old chat conversation
    st.session_state.chat_history = []

st.divider()

# ----------------------------------------------------------
# DISPLAY PREDICTION RESULT (reads from session_state, so it
# stays visible even after chat interactions trigger reruns)
# ----------------------------------------------------------
result = st.session_state.prediction_result

if result is not None:
    st.subheader("📊 Prediction Result")

    if result["prediction"] == 1:
        st.error(f"⚠️ **FAILURE PREDICTED** — Confidence: {result['confidence_pct']:.1f}%")
        st.write("Recommendation: Schedule maintenance check soon.")
    else:
        st.success(f"✅ **NO FAILURE PREDICTED** — Confidence: {result['confidence_pct']:.1f}%")
        st.write("Machine appears to be operating normally.")

    prob_df = pd.DataFrame({
        "Outcome": ["No Failure", "Failure"],
        "Probability": [result["probability"][0], result["probability"][1]]
    })
    st.bar_chart(prob_df.set_index("Outcome"))

    # ----------------------------------------------------------
    # AI MAINTENANCE ADVISOR (Gemini) - generated once at prediction time
    # ----------------------------------------------------------
    st.subheader("🔧 Maintenance Advisor")
    st.info(result["ai_response"])

    # ----------------------------------------------------------
    # NATURAL LANGUAGE Q&A CHAT - ask follow-up questions
    # ----------------------------------------------------------
    st.subheader("💬 Ask a Question About This Prediction")
    st.caption(
        "e.g. \"Why is this machine predicted to fail?\" or "
        "\"What should I check first?\""
    )

    # Show previous chat turns
    for turn in st.session_state.chat_history:
        with st.chat_message(turn["role"]):
            st.write(turn["content"])

    user_question = st.chat_input("Ask about this prediction...")

    if user_question:
        # Show the user's message immediately
        with st.chat_message("user"):
            st.write(user_question)
        st.session_state.chat_history.append({"role": "user", "content": user_question})

        # Get Gemini's answer using the sensor context + chat history
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                answer = ask_gemini_question(
                    user_question,
                    result["sensor_values"],
                    result["prediction_label"],
                    result["confidence_pct"],
                    st.session_state.chat_history,
                )
            st.write(answer)
        st.session_state.chat_history.append({"role": "assistant", "content": answer})
else:
    st.info("👆 Enter sensor readings above and click **Predict Machine Health** to get started.")

st.divider()

# ----------------------------------------------------------
# SHOW SAVED CHARTS (if available) FROM THE TRAINING SCRIPT
# ----------------------------------------------------------
st.subheader("📈 Model Insights (from training)")

img_col1, img_col2 = st.columns(2)

with img_col1:
    if os.path.exists("feature_importance.png"):
        st.image("feature_importance.png", caption="Feature Importance")

with img_col2:
    if os.path.exists("confusion_matrix.png"):
        st.image("confusion_matrix.png", caption="Confusion Matrix (Test Set)")

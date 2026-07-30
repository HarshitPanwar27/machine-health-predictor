# ⚙️ Machine Health Predictor

**An interactive ML-powered system that predicts industrial machine failure from sensor data — and explains its reasoning in plain English through a generative AI advisor.**

This project combines a supervised classification model with a Google Gemini-powered conversational layer, turning a raw prediction into an explainable, actionable maintenance recommendation — deployed as a live web application.

![Sensor Inputs](screenshots/sensor_inputs.png)

---

## 🎯 Problem Statement

Unplanned equipment failure is one of the costliest problems in industrial operations. This project builds a predictive maintenance system that:
1. Classifies machine health (Failure / No Failure) from sensor telemetry
2. Explains *why* the model made that prediction, in accessible language
3. Lets a user interrogate the prediction conversationally, without needing to understand the underlying model

---

## 🧠 Machine Learning Component

| Aspect | Detail |
|---|---|
| **Algorithm** | Random Forest Classifier (200 estimators) |
| **Task** | Binary classification — Failure vs. No Failure |
| **Features** | Temperature, vibration, rotational speed, pressure, tool wear, machine type |
| **Test Accuracy** | ~81.5% on held-out test data |
| **Evaluation** | Confusion matrix, precision/recall via `classification_report` |
| **Explainability** | Feature importance extracted directly from the trained model |

![Prediction Result](screenshots/prediction_result.png)

**Key finding:** Feature importance analysis shows **vibration is the strongest predictor of failure** (43% importance), followed by tool wear (18.5%) and temperature (14%) — consistent with real-world rotating machinery failure modes, where mechanical instability typically precedes thermal or pressure anomalies.

<table>
<tr>
<td width="50%">

![Feature Importance](feature_importance.png)

</td>
<td width="50%">

![Confusion Matrix](confusion_matrix.png)

</td>
</tr>
</table>

---

## 🤖 Generative AI Component

Raw predictions aren't useful to a non-technical operator — so this project layers **Google's Gemini API** on top of the ML model to close that gap:

- **Grounded explanation generation**: after each prediction, the sensor readings + model output are passed to Gemini with an explicit instruction to reason only from the provided data — not to hallucinate readings it wasn't given
- **Conversational follow-up (context-injected chat)**: a chat interface lets users ask free-form questions ("Why is this predicted to fail?"); each query is sent to Gemini along with the original sensor context *and* prior conversation turns, enabling coherent multi-turn dialogue
- **Stateful session design**: Streamlit reruns the entire script on every interaction — a subtle bug this project explicitly solves using `st.session_state` to persist the prediction and chat history, avoiding both lost context *and* redundant, wasteful API calls on every chat message

![Maintenance Advisor and Chat](screenshots/maintenance_advisor_chat.png)

---

## ✨ Product Features

- 🚗 **Relatable machine framing** — 9 everyday machines (car engine, AC compressor, washing machine motor...) mapped to the model's internal duty-tier categories, making the tool usable by non-engineers
- 🟢🟡🔴 **One-click scenario presets** — Healthy / Needs Attention / Critical, so users don't need domain knowledge to explore the model
- 🏷️ **Plain-English sensor tags** — live descriptive labels ("Running Hot", "Calm & Steady") alongside raw values
- 📊 **Full model transparency** — an expandable panel exposes the algorithm and features in use

---

## 🛠️ Tech Stack

| Layer | Tools |
|---|---|
| Data & Modeling | Python, pandas, NumPy, scikit-learn |
| Visualization | Matplotlib, Seaborn |
| Web App | Streamlit |
| Generative AI | Google Gemini API (`google-genai` SDK) |
| Config Management | `python-dotenv` |

---

## 📈 Pipeline

1. Generate and clean sensor data (handle missing values)
2. Encode categorical machine-type data
3. Train a Random Forest classifier on an 80/20 split
4. Evaluate with accuracy, confusion matrix, and classification report
5. Persist the trained model (`joblib`) for reuse in the web app
6. Serve live predictions through Streamlit, with Gemini-generated explanations layered on top

---

## 🚀 Setup & Installation

**1. Clone and install dependencies**
```bash
git clone https://github.com/HarshitPanwar27/machine-health-predictor.git
cd machine-health-predictor
pip install -r requirements.txt
```

**2. Train the model**
```bash
python machine_health_predictor.py
```
Generates the dataset, trains the model, and saves `model.pkl`, `label_encoder.pkl`, `feature_cols.pkl`, `feature_importance.png`, `confusion_matrix.png`, and `project_report.txt`.

**3. Enable the AI advisor (optional)**

Get a free key from [Google AI Studio](https://aistudio.google.com), then create a `.env` file:

GEMINI_API_KEY=your_key_here

Without this, predictions still work — the AI sections simply show a setup prompt instead.

**4. Run the app**
```bash
streamlit run app.py
```
Opens at `http://localhost:8501`.

---

## 📁 Project Structure

```text
machine_health_predictor/
├── machine_health_predictor.py      # Data generation, training, evaluation
├── app.py                           # Streamlit frontend + Gemini integration
├── requirements.txt
├── model.pkl
├── label_encoder.pkl
├── feature_cols.pkl
├── feature_importance.png
├── confusion_matrix.png
├── project_report.txt
└── screenshots/
```


---

## 🔄 Roadmap / Future Improvements

- Swap synthetic data for a real-world dataset (Kaggle's Machine Predictive Maintenance Classification Dataset)
- Hyperparameter tuning via `GridSearchCV`
- Model comparison (Logistic Regression, Gradient Boosting) with cross-validation
- Persistent prediction history/logging per session

---

## 🎓 Relevance

This project sits at the intersection of **classical ML (scikit-learn), sensor/signal data, and applied generative AI** — combining a predictive model with an LLM-powered explanation layer, a pattern increasingly used in real production ML systems where model outputs need to be interpretable to non-technical stakeholders.
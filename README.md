# ⚙️ Machine Health Predictor

Predict whether an industrial machine is about to **fail** — using real
sensor readings, a trained Random Forest model, and an AI advisor that
explains the "why" in plain English.

No engineering background needed to use it: pick a familiar machine
(car engine, AC compressor, washing machine motor...), try a one-click
example scenario, and get an instant, human-readable diagnosis.

---

## 🔍 See It In Action

### Enter readings — or just pick a scenario
Every slider comes with a plain-English tag ("Calm & Steady", "Running
Hot") instead of raw numbers only, and three one-click presets let you
try Healthy, Warning, or Critical scenarios instantly.

![Sensor Inputs](screenshots/sensor_inputs.png)

### Get an instant prediction
A Random Forest model classifies the machine as Failure / No Failure,
with a confidence score and probability breakdown.

![Prediction Result](screenshots/prediction_result.png)

### Ask the Maintenance Advisor anything
Beyond the raw prediction, an AI advisor explains *which* readings
drove the result and *what* to do next — and you can keep asking
follow-up questions in plain English.

![Maintenance Advisor and Chat](screenshots/maintenance_advisor_chat.png)

---

## 🧠 What's Under the Hood

The model is trained on sensor data and evaluated with standard
classification metrics — not a black box.

<table>
<tr>
<td width="50%">

**Feature Importance**
Vibration turned out to be the single strongest predictor of failure,
followed by tool wear and temperature.

![Feature Importance](feature_importance.png)

</td>
<td width="50%">

**Confusion Matrix**
Evaluated on a held-out test set — 210 true negatives, 116 true
positives, for ~81.5% accuracy.

![Confusion Matrix](confusion_matrix.png)

</td>
</tr>
</table>

---

## ✨ Features

- 🔧 **Sensor-based prediction** — temperature, vibration, pressure,
  rotational speed, and tool wear feed a Random Forest classifier
- 🚗 **Relatable machine types** — 9 everyday machines across 3 duty
  tiers, instead of abstract technical categories
- 🟢🟡🔴 **One-click example scenarios** — Healthy, Needs Attention, or
  Critical — no need to guess realistic sensor values
- 🏷️ **Plain-English readings** — every slider shows a live descriptive
  tag alongside the raw number
- 🔧 **Maintenance Advisor** — an automatic, plain-language explanation
  and recommendation after every prediction
- 💬 **Conversational Q&A** — ask follow-up questions about the current
  prediction in your own words
- 📊 **Model transparency** — an expandable panel shows the algorithm
  and features used, backed by real feature-importance and
  confusion-matrix charts

## 🛠️ Tech Stack

| Layer | Tools |
|---|---|
| Data & Modeling | Python, pandas, NumPy, scikit-learn |
| Visualization | Matplotlib, Seaborn |
| Web App | Streamlit |
| Generative AI | Google Gemini API |

## 📈 How It Works

1. Generates a sensor dataset and cleans missing values
2. Encodes categorical data (machine type)
3. Trains a Random Forest classifier
4. Evaluates accuracy, confusion matrix, and classification report
5. Saves the trained model, charts, and a written report
6. A Streamlit web app loads the trained model for live, interactive use

## 🚀 Setup & Installation

**1. Clone this repo and install dependencies**
```bash
git clone <your-repo-url>
cd machine_health_predictor
pip install -r requirements.txt
```

**2. Train the model**
```bash
python machine_health_predictor.py
```
This generates the dataset, trains the model, and saves `model.pkl`,
`label_encoder.pkl`, `feature_cols.pkl`, `feature_importance.png`,
`confusion_matrix.png`, and `project_report.txt`.

**3. Set up the AI features (optional but recommended)**

Get a free API key from [Google AI Studio](https://aistudio.google.com)
(no credit card required), then create a `.env` file in the project
folder:
```
GEMINI_API_KEY=your_key_here
```
This key is excluded from version control via `.gitignore`. Without it,
the app still works for predictions — the AI sections just show a
short setup message instead.

**4. Run the web app**
```bash
streamlit run app.py
```
Opens automatically at `http://localhost:8501`.

## 📁 Project Structure

```
machine_health_predictor/
├── machine_health_predictor.py   # Trains the model, saves charts + report
├── app.py                        # Streamlit web app (frontend)
├── requirements.txt              # Python dependencies
├── model.pkl                     # Trained model
├── label_encoder.pkl             # Saved encoder
├── feature_cols.pkl              # Feature column order
├── sensor_data.csv               # Dataset used
├── feature_importance.png        # Model insight chart
├── confusion_matrix.png          # Model evaluation chart
├── project_report.txt            # Written summary
└── screenshots/                  # App screenshots for this README
```

## 🔄 Using a Real Dataset Instead

To swap in real-world data, search Kaggle for **"Machine Predictive
Maintenance Classification Dataset"** — it has similar columns
(temperature, torque, tool wear, rotational speed, failure type).
Replace the `generate_sensor_data()` call in `machine_health_predictor.py`
with `pd.read_csv("your_file.csv")`.

## 🎓 Why This Fits ECE

This project works directly with **sensor signal data** (temperature,
vibration, pressure) rather than business or financial data, making it
relevant to **industrial IoT, embedded systems, and condition-based
monitoring** — a real application area for engineers working on sensor
interfacing and signal-based decision systems.

# CropGuide — Climate-Based Crop Management Recommendation System
## Final Year Project | Department of Computer Science | 2025

---

## How to Run the Web App (Step by Step)

### Step 1 — Make sure Python is installed
Open your terminal (Command Prompt on Windows, Terminal on Mac/Linux) and type:
```
python --version
```
You should see Python 3.x.x. If not, download Python from https://python.org

---

### Step 2 — Install the required libraries
In your terminal, navigate to this folder and run:
```
pip install flask scikit-learn pandas numpy
```
Wait for it to finish (this only needs to be done once).

---

### Step 3 — Run the application
In your terminal, inside this folder, run:
```
python app.py
```
You will see something like:
```
 * Running on http://127.0.0.1:5000
```

---

### Step 4 — Open in your browser
Open your web browser and go to:
```
http://127.0.0.1:5000
```

The app is now running! You can use it to get crop recommendations.

---

## Pages in the App

| Page | URL | What it does |
|------|-----|-------------|
| Home | http://127.0.0.1:5000 | Input form — enter your climate and soil values |
| Results | (automatic after submitting) | Shows recommendations and management guidance |
| About | http://127.0.0.1:5000/about | Shows model accuracy results and system info |

---

## Project Structure

```
cropapp/
├── app.py                    ← Main Flask application
├── requirements.txt          ← Required Python libraries
├── data/
│   ├── crop_recommendation.csv   ← Training dataset (2200 records, 22 crops)
│   └── knowledge_base.json       ← Agronomic management guidance database
├── model/
│   ├── model.pkl             ← Trained Random Forest model
│   ├── scaler.pkl            ← Fitted StandardScaler
│   ├── encoder.pkl           ← Label encoder
│   ├── results.json          ← Algorithm comparison results
│   └── feature_importance.json ← Feature importance scores
├── templates/
│   ├── index.html            ← Home page / input form
│   ├── results.html          ← Recommendation results page
│   └── about.html            ← Model results and system info
└── static/
    └── css/
        └── style.css         ← All styling
```

---

## Test Values to Try

**Scenario 1 — Rice conditions:**
N=80, P=45, K=45, Temperature=24, Humidity=85, pH=6.2, Rainfall=200

**Scenario 2 — Maize conditions:**
N=75, P=60, K=60, Temperature=22, Humidity=65, pH=6.5, Rainfall=90

**Scenario 3 — Drought-tolerant legume:**
N=20, P=65, K=65, Temperature=28, Humidity=45, pH=6.8, Rainfall=45

**Scenario 4 — Fruit crop:**
N=25, P=130, K=200, Temperature=14, Humidity=90, pH=6.2, Rainfall=150

---

## To stop the app
Press CTRL+C in the terminal where the app is running.

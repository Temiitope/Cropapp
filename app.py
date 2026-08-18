from flask import Flask, render_template, request, jsonify
import pickle
import json
import numpy as np
import os

app = Flask(__name__)

BASE = os.path.dirname(__file__)

# Load model artefacts
with open(os.path.join(BASE, 'model', 'model.pkl'), 'rb') as f:
    model = pickle.load(f)
with open(os.path.join(BASE, 'model', 'scaler.pkl'), 'rb') as f:
    scaler = pickle.load(f)
with open(os.path.join(BASE, 'model', 'encoder.pkl'), 'rb') as f:
    encoder = pickle.load(f)
with open(os.path.join(BASE, 'model', 'results.json'), 'r') as f:
    model_results = json.load(f)
with open(os.path.join(BASE, 'model', 'feature_importance.json'), 'r') as f:
    feature_importance = json.load(f)
with open(os.path.join(BASE, 'model', 'dataset_info.json'), 'r') as f:
    dataset_info = json.load(f)
with open(os.path.join(BASE, 'data', 'knowledge_base.json'), 'r') as f:
    knowledge_base = json.load(f)


def get_guidance(crop, N, P, K, temperature, humidity, ph, rainfall):
    kb = knowledge_base.get(crop.lower().replace(' ', ''))
    if not kb:
        # Try matching by removing spaces
        for key in knowledge_base:
            if key.replace(' ','') == crop.lower().replace(' ',''):
                kb = knowledge_base[key]
                break
    if not kb:
        return None

    guidance = {}

    # ── Irrigation ────────────────────────────────────────────────────────────
    rain_min = kb.get('irrigation_min', 80)
    rain_max = kb.get('irrigation_max', 200)
    if rainfall < rain_min:
        guidance['irrigation'] = {'level': 'low', 'text': kb['irrigation']['low']}
    elif rainfall > rain_max:
        guidance['irrigation'] = {'level': 'high', 'text': kb['irrigation']['high']}
    else:
        guidance['irrigation'] = {'level': 'adequate', 'text': kb['irrigation']['adequate']}

    # ── Fertiliser ────────────────────────────────────────────────────────────
    fert = kb['fertiliser']
    fert_advice = [fert['advice']]
    deficiencies = []
    excesses = []

    if N < fert['N_req'] * 0.7:
        deficiencies.append(f"Nitrogen is LOW ({N} mg/kg vs recommended {fert['N_req']} mg/kg) — apply nitrogen-rich fertiliser such as urea or CAN.")
    elif N > fert['N_req'] * 1.5:
        excesses.append(f"Nitrogen is HIGH ({N} mg/kg) — avoid additional nitrogen application to prevent excessive vegetative growth.")

    if P < fert['P_req'] * 0.7:
        deficiencies.append(f"Phosphorus is LOW ({P} mg/kg vs recommended {fert['P_req']} mg/kg) — apply single superphosphate or DAP.")
    elif P > fert['P_req'] * 1.5:
        excesses.append(f"Phosphorus is HIGH ({P} mg/kg) — no additional phosphorus application needed.")

    if K < fert['K_req'] * 0.7:
        deficiencies.append(f"Potassium is LOW ({K} mg/kg vs recommended {fert['K_req']} mg/kg) — apply muriate of potash (MOP) or sulphate of potash.")
    elif K > fert['K_req'] * 1.5:
        excesses.append(f"Potassium is HIGH ({K} mg/kg) — no additional potassium application needed.")

    if ph < fert['pH_min'] or ph > fert['pH_max']:
        fert_advice.append(fert['pH_advice'])

    guidance['fertiliser'] = {
        'advice': fert['advice'],
        'deficiencies': deficiencies,
        'excesses': excesses,
        'ph_advice': fert['pH_advice'] if (ph < fert['pH_min'] or ph > fert['pH_max']) else None
    }

    # ── Pest and Disease Risk ─────────────────────────────────────────────────
    pests = kb['pests']
    high_temp = pests.get('high_risk_temp', 28)
    high_hum  = pests.get('high_risk_humidity', 75)
    if temperature >= high_temp and humidity >= high_hum:
        risk_level = 'high'
        risk_text  = pests['high_risk']
    elif temperature >= high_temp * 0.85 or humidity >= high_hum * 0.85:
        risk_level = 'moderate'
        risk_text  = pests['moderate_risk']
    else:
        risk_level = 'low'
        risk_text  = pests['low_risk']

    guidance['pests'] = {
        'level': risk_level,
        'text': risk_text,
        'common': pests['common']
    }

    # ── Planting Timing ───────────────────────────────────────────────────────
    planting = kb['planting']
    if temperature < planting['temp_min']:
        plant_status = 'not_suitable'
        plant_text = (f"Current temperature ({temperature}°C) is below the minimum germination threshold "
                      f"of {planting['temp_min']}°C for {crop}. Delay planting until conditions warm. "
                      + planting['advice'])
    elif temperature < planting['temp_opt_min']:
        plant_status = 'marginal'
        plant_text = (f"Temperature ({temperature}°C) is within the planting range but below the optimal "
                      f"window of {planting['temp_opt_min']}–{planting['temp_opt_max']}°C. "
                      f"Germination may be slow. " + planting['advice'])
    elif temperature > planting['temp_opt_max']:
        plant_status = 'hot'
        plant_text = (f"Temperature ({temperature}°C) exceeds the optimal range for {crop}. "
                      f"Plant early in the morning and ensure adequate irrigation at establishment. "
                      + planting['advice'])
    else:
        plant_status = 'optimal'
        plant_text = (f"Temperature ({temperature}°C) is within the optimal planting window "
                      f"({planting['temp_opt_min']}–{planting['temp_opt_max']}°C). "
                      f"Conditions are suitable for planting now. " + planting['advice'])

    if rainfall < planting.get('rain_min', 30):
        plant_text += f" Note: Current rainfall ({rainfall}mm) is below the minimum establishment requirement of {planting.get('rain_min', 30)}mm — ensure supplemental irrigation at planting."

    guidance['planting'] = {'status': plant_status, 'text': plant_text}

    return guidance


def build_explanation(crop, proba, inputs):
    """Generate natural language explanation from feature importances."""
    N, P, K, temperature, humidity, ph, rainfall = inputs
    fi = feature_importance

    # Find top 3 features by importance
    sorted_fi = sorted(fi.items(), key=lambda x: x[1], reverse=True)
    top3 = sorted_fi[:3]

    parts = []
    mapping = {
        'Humidity': f"humidity ({humidity}%)",
        'Rainfall': f"rainfall ({rainfall}mm)",
        'Temperature': f"temperature ({temperature}°C)",
        'pH': f"soil pH ({ph})",
        'N': f"nitrogen level ({N} mg/kg)",
        'P': f"phosphorus level ({P} mg/kg)",
        'K': f"potassium level ({K} mg/kg)",
    }
    for feat, _ in top3:
        if feat in mapping:
            parts.append(mapping[feat])

    return f"Recommended based on your {', '.join(parts[:-1])} and {parts[-1]}, which closely match the optimal growing conditions for {crop.title()}."


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    try:
        N           = float(request.form['N'])
        P           = float(request.form['P'])
        K           = float(request.form['K'])
        temperature = float(request.form['temperature'])
        humidity    = float(request.form['humidity'])
        ph          = float(request.form['ph'])
        rainfall    = float(request.form['rainfall'])

        # Validate ranges
        errors = []
        if not (0 <= N <= 140):    errors.append("Nitrogen (N) must be between 0 and 140 mg/kg")
        if not (0 <= P <= 145):    errors.append("Phosphorus (P) must be between 0 and 145 mg/kg")
        if not (0 <= K <= 210):    errors.append("Potassium (K) must be between 0 and 210 mg/kg")
        if not (0 <= temperature <= 50): errors.append("Temperature must be between 0 and 50°C")
        if not (0 <= humidity <= 100):   errors.append("Humidity must be between 0 and 100%")
        if not (0 <= ph <= 14):    errors.append("pH must be between 0 and 14")
        if not (0 <= rainfall <= 400):   errors.append("Rainfall must be between 0 and 400mm")

        if errors:
            return render_template('index.html', errors=errors,
                                   form_values=request.form)

        features = np.array([[N, P, K, temperature, humidity, ph, rainfall]])
        features_scaled = scaler.transform(features)

        # Get top 3 predictions with probabilities
        proba = model.predict_proba(features_scaled)[0]
        top3_idx = proba.argsort()[-3:][::-1]

        recommendations = []
        for i, idx in enumerate(top3_idx):
            crop = encoder.classes_[idx]
            confidence = round(proba[idx] * 100, 1)
            explanation = build_explanation(crop, confidence, [N, P, K, temperature, humidity, ph, rainfall])
            kb_info = knowledge_base.get(crop, {})
            recommendations.append({
                'rank': i + 1,
                'crop': crop.title(),
                'crop_key': crop,
                'confidence': confidence,
                'explanation': explanation,
                'emoji': kb_info.get('emoji', '🌱'),
                'description': kb_info.get('description', '')
            })

        # Guidance for top recommendation
        top_crop = encoder.classes_[top3_idx[0]]
        guidance = get_guidance(top_crop, N, P, K, temperature, humidity, ph, rainfall)

        return render_template('results.html',
                               recommendations=recommendations,
                               guidance=guidance,
                               top_crop=top_crop.title(),
                               inputs={'N': N, 'P': P, 'K': K,
                                       'temperature': temperature,
                                       'humidity': humidity,
                                       'ph': ph,
                                       'rainfall': rainfall})

    except ValueError as e:
        return render_template('index.html',
                               errors=["Please enter valid numbers in all fields."],
                               form_values=request.form)


@app.route('/about')
def about():
    return render_template('about.html',
                           model_results=model_results,
                           feature_importance=feature_importance,
                           dataset_info=dataset_info)


if __name__ == '__main__':
    app.run(debug=True)


@app.route('/guidance/<crop_key>')
def guidance_ajax(crop_key):
    """AJAX endpoint for fetching guidance for alternative crops."""
    try:
        N           = float(request.args.get('N', 50))
        P           = float(request.args.get('P', 50))
        K           = float(request.args.get('K', 50))
        temperature = float(request.args.get('temperature', 25))
        humidity    = float(request.args.get('humidity', 70))
        ph          = float(request.args.get('ph', 6.5))
        rainfall    = float(request.args.get('rainfall', 100))

        guidance = get_guidance(crop_key, N, P, K, temperature, humidity, ph, rainfall)
        if guidance:
            return jsonify(guidance)
        return jsonify({'error': 'Crop not found'})
    except Exception as e:
        return jsonify({'error': str(e)})

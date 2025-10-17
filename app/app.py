import os
from flask import Flask, request, jsonify, render_template
import pandas as pd
import joblib
try:
    import google.generativeai as genai
    genai.configure(api_key=os.getenv('AIzaSyAfIzQNrxi5g7tYub2pyUnAotD6KtiKzKQ'))
    USE_GEMINI = True
except ImportError:
    USE_GEMINI = False

app = Flask(__name__)

# Robust model path
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
MODEL_PATH = os.path.join(ROOT, 'model', 'health_model.pkl')
model = joblib.load(MODEL_PATH)

# Symptoms list
symptoms = ['fever','cough','headache','fatigue','sore_throat','nausea','vomiting','diarrhea','shortness_of_breath','loss_of_smell']

# Advice dictionary
advice = {
    'Flu': 'Rest, hydrate, OTC medicines. See doctor if symptoms worsen.',
    'Cold': 'Rest, warm fluids, gargle salt water. Over the counter meds for relief.',
    'Migraine': 'Rest in a dark room, OTC pain relievers. Consult neurologist for recurring attacks.',
    'Typhoid': 'Seek medical attention. Antibiotics are required.',
    'COVID-19': 'Isolate, get tested, seek medical care if breathing difficulty occurs.',
    'Food Poisoning': 'Hydrate, rest, seek medical care if severe.',
    'Diarrhea': 'Hydrate with ORS, avoid anti-diarrheal drugs in some cases, see a doctor if severe.',
    'SoreThroat': 'Gargle warm salt water, lozenges, rest voice. See doctor if severe.',
    'Asthma': 'Use prescribed inhaler. Seek urgent care if severe shortness of breath.',
    'Healthy': 'No major symptoms detected. Maintain a healthy lifestyle.'
}



@app.route('/', methods=['GET', 'POST'])
def home():
    if request.method == 'POST':
        symptom_text = request.form.get('symptomText', '').lower()
        # Parse text input using Gemini if available
        if USE_GEMINI and os.getenv('GOOGLE_API_KEY') and symptom_text.strip():
            try:
                model_ai = genai.GenerativeModel('gemini-pro')
                prompt = f"Extract the symptoms from the following text: '{symptom_text}'. Possible symptoms: {', '.join([s.replace('_', ' ') for s in symptoms])}. Return only a comma-separated list of matched symptoms, nothing else."
                response = model_ai.generate_content(prompt)
                extracted = [s.strip().lower() for s in response.text.strip().split(',') if s.strip()]
                detected_symptoms = [s for s in extracted if s in [sym.replace('_', ' ') for sym in symptoms]]
                input_vec = [1 if sym.replace('_', ' ') in detected_symptoms else 0 for sym in symptoms]
            except Exception as e:
                print(f"Gemini parsing error: {e}")
                input_vec = [1 if s.replace('_', ' ') in symptom_text else 0 for s in symptoms]
                detected_symptoms = [s.replace('_', ' ') for s, v in zip(symptoms, input_vec) if v == 1]
        else:
            input_vec = [1 if s.replace('_', ' ') in symptom_text else 0 for s in symptoms]
            detected_symptoms = [s.replace('_', ' ') for s, v in zip(symptoms, input_vec) if v == 1]
        input_df = pd.DataFrame([input_vec], columns=symptoms)
        pred = model.predict(input_df)[0]
        if USE_GEMINI and os.getenv('GOOGLE_API_KEY'):
            try:
                model_ai = genai.GenerativeModel('gemini-pro')
                response = model_ai.generate_content(f"Provide health advice for someone diagnosed with {pred}. Keep it concise and professional.")
                adv = response.text.strip()
            except Exception as e:
                print(f"Gemini error: {e}")
                adv = advice.get(pred, 'Consult a healthcare professional for proper diagnosis.')
        else:
            adv = advice.get(pred, 'Consult a healthcare professional for proper diagnosis.')
        return render_template('index.html', prediction=pred, advice=adv, symptoms=symptoms, detected=detected_symptoms)
    return render_template('index.html', prediction=None, advice=None, symptoms=symptoms, detected=[])

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    input_vec = [data.get(s, 0) for s in symptoms]
    input_df = pd.DataFrame([input_vec], columns=symptoms)
    pred = model.predict(input_df)[0]
    adv = advice.get(pred, 'Consult a healthcare professional for proper diagnosis.')
    return jsonify({'prediction': pred, 'advice': adv})

if __name__ == '__main__':
    app.run(debug=True)

import os
import speech_recognition as sr
import pyttsx3
import joblib
import pandas as pd

# Robust model path
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
MODEL_PATH = os.path.join(ROOT, 'model', 'health_model.pkl')
model = joblib.load(MODEL_PATH)

symptoms = ['fever','cough','headache','fatigue','sore_throat','nausea','vomiting','diarrhea','shortness_of_breath','loss_of_smell']

advice = {
    'Flu': 'Rest, hydrate, and take over the counter medicines. See doctor if symptoms worsen.',
    'Cold': 'Rest, warm fluids, gargle salt water. Over the counter meds for relief.',
    'Migraine': 'Rest in a dark room and consider OTC pain relievers. Consult a neurologist for recurring attacks.',
    'Typhoid': 'Seek medical attention. Antibiotics are required.',
    'COVID-19': 'Isolate, get tested, and seek medical care if you have difficulty breathing.',
    'Food Poisoning': 'Hydrate, rest, and seek medical care if severe.',
    'Diarrhea': 'Hydrate with ORS. See a doctor if severe.',
    'SoreThroat': 'Gargle warm salt water and use lozenges. See doctor if severe.',
    'Asthma': 'Use your prescribed inhaler and seek urgent care if severe shortness of breath.',
    'Healthy': 'No major symptoms detected. Maintain a healthy lifestyle.'
}

engine = pyttsx3.init()
recognizer = sr.Recognizer()
mic = sr.Microphone()

def speak(text):
    engine.say(text)
    engine.runAndWait()

def listen(prompt=None, timeout=5):
    if prompt:
        speak(prompt)
    with mic as source:
        recognizer.adjust_for_ambient_noise(source, duration=0.5)
        try:
            audio = recognizer.listen(source, timeout=timeout)
        except Exception:
            return ''
    try:
        return recognizer.recognize_google(audio)
    except Exception:
        return ''

if __name__ == '__main__':
    speak('Hello, I am your AI health advisor.')
    print('Please answer yes or no to the following symptoms:')
    responses = []
    for s in symptoms:
        ans = listen(f'Do you have {s.replace("_"," ")}? Please say yes or no.', timeout=4)
        print(s, '->', ans)
        if 'yes' in ans.lower():
            responses.append(1)
        else:
            responses.append(0)

    # Predict using DataFrame to match training columns
    input_df = pd.DataFrame([responses], columns=symptoms)
    pred = model.predict(input_df)[0]
    speak(f'The predicted disease is {pred}.')
    speak(advice.get(pred, 'Please consult a healthcare professional for accurate diagnosis.'))
    print('Predicted:', pred)
    print('Advice:', advice.get(pred, 'Consult a healthcare professional.'))

import requests
import json

# Test the /predict endpoint
url = 'http://127.0.0.1:5000/predict'
data = {"fever":1, "cough":0, "headache":1, "fatigue":1, "sore_throat":0, "nausea":0, "vomiting":0, "diarrhea":0, "shortness_of_breath":0, "loss_of_smell":0}

response = requests.post(url, json=data)
if response.status_code == 200:
    print('API Response:', response.json())
else:
    print('Error:', response.status_code, response.text)

AI Health Advisor

Files and structure:
- data/Training.csv : Dataset with symptom columns and 'prognosis' target
- model/health_model.pkl : Saved RandomForest model (created by train_model.py)
- train_model.py : Script to train and save the model
- app/app.py : Streamlit app for web interface
- app/voice_advisor.py : Voice-based advisor using speech_recognition and pyttsx3
- requirements.txt : Python dependencies
- report/ : Contains project report files

How to run:
1. Create a virtual environment and install dependencies:
   python -m venv venv
   venv\Scripts\activate
   pip install -r requirements.txt

2. Train model:
   python train_model.py
   This will create model/health_model.pkl

3. Run Streamlit app:
   streamlit run app/app.py

4. Run voice advisor:
   python app/voice_advisor.py

Notes:
- You may need to install portaudio for pyaudio on Windows. If pip install pyaudio fails, download the appropriate wheel from https://www.lfd.uci.edu/~gohlke/pythonlibs/ and install with pip.
- The dataset provided is a small sample. Replace data/Training.csv with the full Kaggle dataset 'Training.csv' for better results.

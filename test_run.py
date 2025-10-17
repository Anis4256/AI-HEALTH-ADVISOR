import joblib
import os
import pandas as pd

def main():
    path = os.path.join('model', 'health_model.pkl')
    print('Checking model path:', path)
    print('Exists:', os.path.exists(path))
    try:
        model = joblib.load(path)
        print('Model loaded successfully.')
        print('Model classes:', getattr(model, 'classes_', None))

        tests = [
            [1,1,1,1,0,0,0,0,0,0],  # fever, cough, headache, fatigue
            [0,0,0,0,0,0,0,0,0,0],  # healthy
            [1,0,0,0,0,0,0,0,1,0],  # fever + shortness_of_breath
        ]

        cols = ['fever','cough','headache','fatigue','sore_throat','nausea','vomiting','diarrhea','shortness_of_breath','loss_of_smell']

        for t in tests:
            input_df = pd.DataFrame([t], columns=cols)
            pred = model.predict(input_df)[0]
            print('Input:', t, '=> Predicted:', pred)

        print('All test predictions completed.')
    except Exception as e:
        print('ERROR during model load/predict:', repr(e))

if __name__ == '__main__':
    main()

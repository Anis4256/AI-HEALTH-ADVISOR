# AI Health Advisor

## Title
AI Health Advisor: Symptom-based Disease Prediction using Random Forest

## Abstract
This project builds an AI Health Advisor that predicts likely diseases from user-reported symptoms using a Random Forest classifier. The system provides simple advice and supports both a Streamlit web interface and a voice-based advisor.

## Objective
- Predict probable disease from a set of common symptoms.
- Provide immediate advice to the user.
- Demonstrate a simple voice and chat-based interface.

## Tools & Technologies
- Python, pandas, scikit-learn, joblib
- Streamlit for web UI
- speech_recognition and pyttsx3 for voice interface

## Architecture Diagram
(Replace this with a diagram in the Word/PDF report)

## Flowchart
(Replace this with a flowchart in the Word/PDF report)

## Algorithm
1. Load dataset with symptom columns and prognosis target.
2. Train a Random Forest Classifier on symptom vectors.
3. Save trained model.
4. For user inputs (web or voice), convert symptom answers to binary vector, predict using the model, and display/read advice.

## Sample Outputs
- Streamlit: Predicted Disease: Flu. Advice displayed.
- Voice: "The predicted disease is Flu. Rest and hydrate."

## Conclusion
A simple prototype demonstrating symptom-based disease prediction and multi-modal interfaces.

## Future Scope
- Use a larger labeled dataset and more features (age, medical history).
- Improve advice by linking to verified medical resources.
- Add authentication and logging for data collection.


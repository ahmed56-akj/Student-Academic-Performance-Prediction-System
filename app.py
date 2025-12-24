from flask import Flask, render_template, request, jsonify
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import pickle
import os

app = Flask(__name__)

# -----------------------------
# 1️⃣ Load dataset & train model
# -----------------------------
DATA_PATH = "student_performance_dataset.csv"

if not os.path.exists("linear_model.pkl"):
    data = pd.read_csv(DATA_PATH)
    X = data[['Study_Hours', 'Sleep_Hours', 'Attendance', 'Screen_Time']]
    y = data['Final_Marks']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    # Save model for future use
    with open("linear_model.pkl", "wb") as f:
        pickle.dump(model, f)
else:
    # Load pre-trained model
    with open("linear_model.pkl", "rb") as f:
        model = pickle.load(f)

# -----------------------------
# 2️⃣ Routes
# -----------------------------
@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        study = float(request.form["study_hours"])
        sleep = float(request.form["sleep_hours"])
        attendance = float(request.form["attendance"])
        screen = float(request.form["screen_time"])

        features = [[study, sleep, attendance, screen]]
        predicted_marks = model.predict(features)[0]

        return jsonify({"predicted_marks": round(predicted_marks, 2)})
    except Exception as e:
        return jsonify({"error": str(e)})

# -----------------------------
# 3️⃣ Run Flask app
# -----------------------------
if __name__ == "__main__":
    app.run(debug=True)

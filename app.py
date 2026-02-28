from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Load trained model
with open("climate_model.pkl", "rb") as f:
    model, le_transport, le_diet = pickle.load(f)


def get_recommendations(transport, diet, electricity):
    suggestions = []

    if transport == "car":
        suggestions.append("Switch to public transport or cycling to reduce CO2.")
    if diet == "nonveg":
        suggestions.append("Reducing meat consumption can significantly lower emissions.")
    if electricity > 300:
        suggestions.append("Consider energy-efficient appliances and solar panels.")

    if not suggestions:
        suggestions.append("Great job! Your carbon footprint is relatively low.")

    return suggestions


@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    suggestions = []

    if request.method == "POST":
        electricity = float(request.form["electricity"])
        transport = request.form["transport"]
        diet = request.form["diet"]

        # Encode inputs
        transport_encoded = le_transport.transform([transport])[0]
        diet_encoded = le_diet.transform([diet])[0]

        prediction = model.predict([[electricity, transport_encoded, diet_encoded]])
        result = round(prediction[0], 2)

        suggestions = get_recommendations(transport, diet, electricity)

    return render_template("index.html", result=result, suggestions=suggestions)


if __name__ == "__main__":
    app.run(debug=True)

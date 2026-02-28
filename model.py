import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder
import pickle

# Load dataset
data = pd.read_csv("climate_data.csv")

# Encode categorical columns
le_transport = LabelEncoder()
le_diet = LabelEncoder()

data["transport_type"] = le_transport.fit_transform(data["transport_type"])
data["diet_type"] = le_diet.fit_transform(data["diet_type"])

X = data[["electricity_kwh", "transport_type", "diet_type"]]
y = data["carbon_footprint"]

# Train model
model = LinearRegression()
model.fit(X, y)

# Save model and encoders
with open("climate_model.pkl", "wb") as f:
    pickle.dump((model, le_transport, le_diet), f)

print("Model trained and saved!")

import pandas as pd
import joblib

from sklearn.ensemble import IsolationForest

# Load training dataset
df = pd.read_csv("data/cpu_metrics.csv")

X = df[["cpu"]]

# Train ML model
model = IsolationForest(
    n_estimators=100,
    contamination=0.10,
    random_state=42
)

model.fit(X)

# Save trained model
joblib.dump(model, "app/model.pkl")

print("ML Model trained successfully")
print("Model saved to app/model.pkl")

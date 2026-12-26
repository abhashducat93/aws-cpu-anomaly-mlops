import joblib

model = joblib.load("app/model.pkl")

cpu_values = [15, 20, 18, 95, 99]

for cpu in cpu_values:

    prediction = model.predict([[cpu]])

    if prediction[0] == -1:
        result = "ANOMALY"
    else:
        result = "NORMAL"

    print(f"CPU: {cpu}% -> {result}")

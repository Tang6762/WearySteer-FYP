import joblib
scaler = joblib.load("models/wearysteer_scaler.pkl")
print("Mean:", scaler.mean_)
print("Scale:", scaler.scale_)
import joblib

artifacts = {}
joblib.dump(artifacts, "weights.joblib")
print("Saved weights.joblib (dummy zero — always predicts 0)")

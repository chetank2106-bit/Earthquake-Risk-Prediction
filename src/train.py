import joblib
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

data = pd.read_csv("data/processed/features.csv")
cols = ["avg_so_far", "prev_1", "prev_5", "smooth_250", "smooth_700"]

# Saal ke hisaab se split (random split bilkul nahi)
train = data[data["year"].between(2000, 2014)]
test = data[data["year"].between(2018, 2025)].copy()

model = HistGradientBoostingClassifier(
    max_iter=90, early_stopping=False, random_state=42
)
model.fit(train[cols], train["target"])

# Har cell ke liye earthquake ki probability
test["risk"] = model.predict_proba(test[cols])[:, 1]

joblib.dump(model, "models/earthquake_model.joblib")
test.to_csv("data/processed/test_predictions.csv", index=False)

print("Training rows:", len(train))
print("Testing rows:", len(test))
print("Highest risk:", round(test["risk"].max(), 3))
print("Model save ho gaya")
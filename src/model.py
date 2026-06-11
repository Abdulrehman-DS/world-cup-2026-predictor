import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (RandomForestClassifier, ExtraTreesClassifier,
                              HistGradientBoostingClassifier)
from sklearn.metrics import accuracy_score

# Load and prepare
df = pd.read_csv("data/clean/match_features.csv")
df["date"] = pd.to_datetime(df["date"])
df = df[df["date"] >= "2006-01-01"]

feature_cols = ["elo_diff", "form_diff", "gd_diff", "neutral", "is_friendly"]

train = df[df["date"] < "2022-01-01"]
test  = df[df["date"] >= "2022-01-01"]

# Line up several algorithms
models = {
    "Logistic Regression":  LogisticRegression(max_iter=1000),
    "Random Forest":        RandomForestClassifier(n_estimators=300, random_state=42),
    "Extra Trees":          ExtraTreesClassifier(n_estimators=300, random_state=42),
    "Gradient Boosting":    HistGradientBoostingClassifier(random_state=42),
}

# Train each, test each, print accuracy
for name, m in models.items():
    m.fit(train[feature_cols], train["result"])
    preds = m.predict(test[feature_cols])
    acc = accuracy_score(test["result"], preds)
    print(f"{name:22s} accuracy: {acc:.3f}")
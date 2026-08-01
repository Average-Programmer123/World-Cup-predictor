import pandas as pd
import os
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import numpy as np
import joblib

os.chdir("archive")
df = pd.read_csv("wc_pred.csv")
df=pd.DataFrame(df)
df=pd.get_dummies(df, columns=["team"], dtype=np.int8)
Y = df["target"]
X = df.drop(columns=["target"])

#this is for training you can remove this after taining
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.01, random_state=42)

model = RandomForestClassifier(n_estimators=200, random_state=42, max_depth=7,min_samples_leaf=4, n_jobs=-1)
calibrated_model = CalibratedClassifierCV(
    estimator=model,
    method="isotonic",
    cv=5
)
calibrated_model.fit(X, Y)
joblib.dump(calibrated_model, "model.pkl")
columns = [
    "team",
    "sum_previous_5_matches",
    "average_attacker_performance",
    "average_midfield_performance",
    "elo_previous_match",
    "expected_goals_previous_match",
    "possession_previous_match",
    "shots_on_target_previous_match",
    "expected_goals_against_previous_match",
    "home_wins",
    "away_wins",
    "shots_and_shots_on_target_previous_match",
    "goal_conversion_rate_previous_match",
]

X_test = pd.DataFrame([
    ["Portugal", 8, 91.2, 89.8, 2055, 2.10, 58.4, 7, 0.72, 12, 8, 18, 0.167],
    ["Germany", 7, 88.6, 91.0, 2020, 1.95, 61.3, 6, 0.85, 11, 7, 17, 0.118],
    ["Italy", 5, 84.9, 88.3, 1965, 1.30, 55.2, 4, 0.92, 9, 6, 12, 0.083],
    ["Belgium", 6, 90.1, 86.7, 1995, 1.75, 52.8, 6, 1.05, 10, 7, 15, 0.133],
    ["Switzerland", 6, 82.7, 84.9, 1875, 1.25, 46.5, 4, 1.10, 8, 5, 10, 0.100],
    ["USA", 9, 85.5, 86.1, 1845, 1.60, 57.0, 5, 0.95, 10, 6, 14, 0.143],
    ["Mexico", 5, 83.1, 82.5, 1810, 1.20, 51.2, 3, 1.30, 9, 5, 11, 0.091],
    ["Colombia", 8, 87.8, 85.6, 1940, 1.85, 54.7, 7, 0.70, 11, 6, 19, 0.263],
    ["Ecuador", 7, 80.5, 83.7, 1830, 1.15, 42.3, 4, 0.88, 8, 4, 10, 0.100],
    ["Senegal", 9, 84.8, 82.9, 1860, 1.55, 44.8, 5, 0.82, 10, 6, 13, 0.154],
    ["South Korea", 8, 86.0, 84.5, 1785, 1.70, 55.5, 6, 1.00, 9, 7, 16, 0.188],
    ["Australia", 6, 79.9, 81.8, 1705, 1.10, 40.5, 3, 1.25, 7, 5, 9, 0.111],
    ["Canada", 7, 84.2, 82.7, 1760, 1.45, 48.9, 5, 1.05, 8, 6, 12, 0.167],
    ["Turkey", 6, 83.7, 85.2, 1795, 1.60, 50.3, 5, 0.90, 9, 5, 14, 0.143],
    ["Austria", 8, 82.8, 87.1, 1825, 1.50, 56.1, 5, 0.80, 10, 6, 15, 0.200],
], columns=columns)


y_test = np.array([
    1, # Portugal win
    0, # Germany loss
    1, # Italy win
    0, # Belgium loss
    1, # Switzerland win
    1, # USA win
    0, # Mexico loss
    1, # Colombia win
    0, # Ecuador loss
    1, # Senegal win
    1, # South Korea win
    0, # Australia loss
    1, # Canada win
    0, # Turkey loss
    1  # Austria win
])
X_test = pd.get_dummies(X_test, columns=["team"])
X_test = X_test.reindex(columns=X.columns, fill_value=0)
m=joblib.load("model.pkl")
Y_pred = m.predict_proba(X_test)
ypred = m.predict(X_test)
ypred = ypred.flatten()
# print("Accuracy:", accuracy_score(y_test, Y_pred))
# print("Classification Report:")
# print(classification_report(y_test, Y_pred))
# print("Confusion Matrix:")
# print(confusion_matrix(y_test, Y_pred))
# print("Loss function (win, loss):")
a = np.nanmean(
    np.where(
        ypred == y_test,
        np.nan,
        0.5 - Y_pred[:, 1].flatten()
    )
)
print(a)

probs = Y_pred[:, 1]-abs(a)

colors = ["green" if p == t else "red" for p, t in zip(ypred, y_test)]

plt.figure(figsize=(10,5))
plt.scatter(range(len(probs)), probs, c=colors, s=80)

plt.axhline(0.5, color="black", linestyle="--", label="Decision threshold")

for i in range(len(probs)):
    plt.text(i, probs[i] + 0.02, str(y_test[i]), ha="center")

plt.xticks(range(len(probs)))
plt.xlabel("Test Sample")
plt.ylabel("Predicted Probability of Win")
plt.title("Random Forest Predictions")
plt.legend()
plt.show()

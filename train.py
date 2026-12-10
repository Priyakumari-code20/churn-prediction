"""Train a model that predicts which telecom customers will leave (churn)."""
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

URL = ("https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
       "master/data/Telco-Customer-Churn.csv")

NUMERIC = ["tenure", "MonthlyCharges"]
CATEGORICAL = ["Contract", "InternetService", "PaymentMethod",
               "TechSupport", "OnlineSecurity", "PaperlessBilling"]

# 1. Load and inspect
df = pd.read_csv(URL)
print("Shape:", df.shape)
print("Churn share:\n", df["Churn"].value_counts(normalize=True))

# TotalCharges is stored as text and has blank values
total = pd.to_numeric(df["TotalCharges"], errors="coerce")
print("Blank TotalCharges:", total.isna().sum())
print("Correlation of TotalCharges with tenure:", round(total.corr(df["tenure"]), 2))
# It largely repeats tenure, so we leave it out of the features.

# 2. A little EDA
print(df.groupby("Contract")["Churn"].apply(lambda s: (s == "Yes").mean()))

# 3. Split (stratify keeps the churn share equal in both parts)
X = df[NUMERIC + CATEGORICAL]
y = (df["Churn"] == "Yes").astype(int)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

# 4. Preprocessing lives inside the pipeline, which prevents data leakage
prep = ColumnTransformer([
    ("num", Pipeline([("fill", SimpleImputer(strategy="median")),
                      ("scale", StandardScaler())]), NUMERIC),
    ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
])

models = {
    "Logistic Regression": LogisticRegression(class_weight="balanced", max_iter=1000),
    "Random Forest": RandomForestClassifier(
        n_estimators=300, max_depth=8, class_weight="balanced", random_state=42),
}

# 5. Compare with 5-fold cross-validation on training data only
scores, pipes = {}, {}
for name, model in models.items():
    pipes[name] = Pipeline([("prep", prep), ("model", model)])
    scores[name] = cross_val_score(
        pipes[name], X_train, y_train, cv=5, scoring="roc_auc").mean()
    print(f"{name}: CV ROC-AUC = {scores[name]:.3f}")

# 6. Pick the winner, then check it once on the test set
best_name = max(scores, key=scores.get)
best = pipes[best_name].fit(X_train, y_train)
pred = best.predict(X_test)
print("\nBest model:", best_name)
print("Test ROC-AUC:", round(roc_auc_score(y_test, best.predict_proba(X_test)[:, 1]), 3))
print(confusion_matrix(y_test, pred))
print(classification_report(y_test, pred, target_names=["Stays", "Leaves"]))

joblib.dump(best, "churn_model.joblib")
print("Saved churn_model.joblib")
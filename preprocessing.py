
import pandas as pd
import json

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Create dataset
data = {
    "age": [20, 21, 22, 23, 24, 25, 26, 27, 28, 29,
            20, 22, 24, 26, 28, 21, 23, 25, 27, 29],
    "marks": [45, 55, 60, 70, 80, 85, 90, 40, 65, 75,
              50, 62, 78, 88, 92, 48, 68, 82, 95, 58],
    "city": ["Pune", "Mumbai", "Pune", "Nagpur", "Mumbai",
             "Pune", "Nagpur", "Mumbai", "Pune", "Nagpur",
             "Mumbai", "Pune", "Nagpur", "Mumbai", "Pune",
             "Nagpur", "Pune", "Mumbai", "Nagpur", "Pune"],
    "result": ["Fail", "Fail", "Fail", "Pass", "Pass",
               "Pass", "Pass", "Fail", "Pass", "Pass",
               "Fail", "Fail", "Pass", "Pass", "Pass",
               "Fail", "Pass", "Pass", "Pass", "Fail"]
}

df = pd.DataFrame(data)

# Add missing values
df.loc[2, "age"] = None
df.loc[5, "city"] = None
df.loc[10, "marks"] = None

# Features and target
X = df.drop("result", axis=1)
y = df["result"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Baseline: numerical features only
numeric_features = ["age", "marks"]

baseline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(random_state=42))
])

baseline.fit(X_train[numeric_features], y_train)

baseline_pred = baseline.predict(X_test[numeric_features])

baseline_accuracy = accuracy_score(y_test, baseline_pred)

# Full preprocessing pipeline
categorical_features = ["city"]

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features)
])

model = Pipeline([
    ("preprocessing", preprocessor),
    ("classifier", LogisticRegression(random_state=42))
])

# Train full pipeline
model.fit(X_train, y_train)

# Predictions
predictions = model.predict(X_test)

pipeline_accuracy = accuracy_score(y_test, predictions)

# Display results
print("Baseline Accuracy:", baseline_accuracy)
print("Pipeline Accuracy:", pipeline_accuracy)

# Save metrics
metrics = {
    "baseline_accuracy": baseline_accuracy,
    "pipeline_accuracy": pipeline_accuracy
}

with open("metrics.json", "w") as file:
    json.dump(metrics, file, indent=4)

print("Metrics saved successfully!")

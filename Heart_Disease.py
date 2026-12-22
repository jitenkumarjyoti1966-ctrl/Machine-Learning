import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier


# ============================================================
# STEP 1: CREATE HEART.CSV DATASET
# ============================================================

if not os.path.exists("heart.csv"):

    print("Creating heart.csv dataset...")

    rng = np.random.default_rng(42)

    n = 303

    age = rng.integers(29, 78, n)
    sex = rng.integers(0, 2, n)
    cp = rng.integers(0, 4, n)

    trestbps = np.clip(
        rng.normal(132, 18, n).round(), 90, 200
    ).astype(int)

    chol = np.clip(
        rng.normal(245, 50, n).round(), 120, 400
    ).astype(int)

    fbs = rng.binomial(1, 0.15, n)
    restecg = rng.integers(0, 3, n)

    thalach = np.clip(
        rng.normal(150 - (age - 50) * 0.45, 22, n).round(),
        70, 205
    ).astype(int)

    exang = rng.binomial(1, 0.33, n)

    oldpeak = np.clip(
        rng.normal(1.0 + 0.45 * exang, 1.0, n),
        0, 6.2
    ).round(1)

    slope = rng.integers(0, 3, n)
    ca = rng.integers(0, 4, n)
    thal = rng.integers(0, 3, n)

    # Synthetic target labels for demonstration only
    score = (
        0.025 * (age - 50)
        + 0.55 * (cp == 0)
        + 0.55 * (cp == 3)
        + 0.45 * exang
        + 0.30 * oldpeak
        + 0.22 * ca
        + 0.18 * (thal == 2)
        - 0.012 * (thalach - 140)
        + rng.normal(0, 0.8, n)
    )

    probability = 1 / (1 + np.exp(-score))

    target = (
        probability > np.median(probability)
    ).astype(int)

    dataset = pd.DataFrame({
        "age": age,
        "sex": sex,
        "cp": cp,
        "trestbps": trestbps,
        "chol": chol,
        "fbs": fbs,
        "restecg": restecg,
        "thalach": thalach,
        "exang": exang,
        "oldpeak": oldpeak,
        "slope": slope,
        "ca": ca,
        "thal": thal,
        "target": target
    })

    dataset.to_csv("heart.csv", index=False)

    print("heart.csv created successfully!")


# ============================================================
# STEP 2: LOAD DATASET
# ============================================================

print("\n====================================")
print("     HEART DISEASE PREDICTION")
print("====================================")

data = pd.read_csv("heart.csv")

print("\nDataset Loaded Successfully!")

print("\nFirst Five Records:")
print(data.head())

print("\nDataset Shape:")
print(data.shape)

print("\nMissing Values:")
print(data.isnull().sum())


# ============================================================
# STEP 3: DATA PREPROCESSING
# ============================================================

# Remove missing values
data = data.dropna()

# Separate input features and target
X = data.drop("target", axis=1)
y = data["target"]

# Validate target classes
if y.nunique() != 2:
    raise ValueError("Target must contain two classes: 0 and 1.")

# Split dataset into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# ============================================================
# STEP 4: FEATURE SCALING
# ============================================================

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)

X_test_scaled = scaler.transform(X_test)


# ============================================================
# STEP 5: INITIALIZE MACHINE LEARNING MODELS
# ============================================================

models = {

    "Logistic Regression":
        LogisticRegression(max_iter=1000),

    "Decision Tree":
        DecisionTreeClassifier(random_state=42),

    "Random Forest":
        RandomForestClassifier(
            n_estimators=100,
            random_state=42
        ),

    "Support Vector Machine":
        SVC(),

    "K-Nearest Neighbors":
        KNeighborsClassifier(n_neighbors=5)
}


# ============================================================
# STEP 6: TRAIN AND TEST MODELS
# ============================================================

results = {}

print("\n========== MODEL TRAINING ==========")

for name, model in models.items():

    model.fit(X_train_scaled, y_train)

    predictions = model.predict(X_test_scaled)

    accuracy = accuracy_score(y_test, predictions) * 100

    results[name] = accuracy

    print("\nAlgorithm:", name)

    print("Accuracy:", round(accuracy, 2), "%")

    print("\nClassification Report:")

    print(
        classification_report(
            y_test,
            predictions,
            zero_division=0
        )
    )


# ============================================================
# STEP 7: COMPARE MODEL ACCURACY
# ============================================================

print("\n========== MODEL COMPARISON ==========")

for name, accuracy in results.items():

    print(name, ":", round(accuracy, 2), "%")


# ============================================================
# STEP 8: SELECT BEST MODEL
# ============================================================

best_model_name = max(results, key=results.get)

best_model = models[best_model_name]

print("\nBest Performing Model:", best_model_name)

print(
    "Best Accuracy:",
    round(results[best_model_name], 2),
    "%"
)


# ============================================================
# STEP 9: SAVE TRAINED MODEL
# ============================================================

joblib.dump(best_model, "heart_disease_model.pkl")

joblib.dump(scaler, "heart_scaler.pkl")

joblib.dump(
    list(X.columns),
    "heart_features.pkl"
)

print("\nModel Saved Successfully!")


# ============================================================
# STEP 10: DISPLAY ACCURACY COMPARISON GRAPH
# ============================================================

plt.figure(figsize=(10, 5))

plt.bar(
    results.keys(),
    results.values()
)

plt.xlabel("Machine Learning Algorithms")

plt.ylabel("Accuracy (%)")

plt.title("Heart Disease Prediction - Model Comparison")

plt.xticks(rotation=25)

plt.ylim(0, 100)

plt.tight_layout()

plt.savefig("model_accuracy.png")

plt.show()


# ============================================================
# STEP 11: TAKE PATIENT DETAILS
# ============================================================

print("\n====================================")
print("          PATIENT DETAILS")
print("====================================")

print("\nEnter the following feature values:")

patient_data = {}

for feature in X.columns:

    while True:

        try:

            value = float(
                input("Enter " + feature + ": ")
            )

            if not np.isfinite(value):
                print("Please enter a valid finite number.")
                continue

            patient_data[feature] = value

            break

        except ValueError:

            print("Invalid input! Please enter a number.")


# ============================================================
# STEP 12: MAKE PREDICTION
# ============================================================

input_data = pd.DataFrame(
    [patient_data],
    columns=X.columns
)

input_scaled = scaler.transform(input_data)

prediction = best_model.predict(input_scaled)


# ============================================================
# STEP 13: DISPLAY FINAL RESULT
# ============================================================

print("\n====================================")
print("          PREDICTION RESULT")
print("====================================")

if prediction[0] == 1:

    print(
        "Model Prediction: Possible presence "
        "of heart disease."
    )

else:

    print(
        "Model Prediction: No heart disease "
        "indication."
    )

print("\nSelected Algorithm:", best_model_name)

print("\nPrediction Completed Successfully!")

print("\n====================================")
print("             PROJECT END")
print("====================================")

print(
    "\nNOTE: This is an educational demonstration, "
    "not a medical diagnostic system."
)

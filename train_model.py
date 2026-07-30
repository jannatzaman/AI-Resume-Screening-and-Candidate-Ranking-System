import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib

# ======================
# LOAD DATASET
# ======================
df = pd.read_csv("dataset.csv")

X_text = df["text"]
y = df["label"]

# ======================
# TF-IDF
# ======================
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(X_text)

# ======================
# TRAIN TEST SPLIT
# ======================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# ======================
# MODEL TRAIN
# ======================
model = RandomForestClassifier(n_estimators=100)
model.fit(X_train, y_train)

# ======================
# ACCURACY
# ======================
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)

print("================================")
print("MODEL ACCURACY:", acc * 100)
print("================================")

# ======================
# SAVE MODEL
# ======================
joblib.dump(model, "model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")

print("MODEL TRAINED & SAVED SUCCESSFULLY")
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import pickle

# ── 1. Load Data ──────────────────────────────────────────────────────────────
df = pd.read_csv("data/sample.csv")
print("Dataset loaded. Shape:", df.shape)
print(df.head())

# ── 2. Features & Target ──────────────────────────────────────────────────────
FEATURES = ["team1_score", "team2_score", "overs_completed", "wickets_lost", "target"]
X = df[FEATURES]
y = df["result"]          # 1 = team1 wins, 0 = team1 loses

# ── 3. Train / Test Split ─────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"\nTraining samples: {len(X_train)}  |  Test samples: {len(X_test)}")

# ── 4. Logistic Regression ────────────────────────────────────────────────────
lr = LogisticRegression(max_iter=1000)
lr.fit(X_train, y_train)
lr_preds = lr.predict(X_test)
lr_acc = accuracy_score(y_test, lr_preds)
print(f"\nLogistic Regression Accuracy : {lr_acc * 100:.1f}%")

# ── 5. Random Forest ──────────────────────────────────────────────────────────
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
rf_preds = rf.predict(X_test)
rf_acc = accuracy_score(y_test, rf_preds)
print(f"Random Forest Accuracy       : {rf_acc * 100:.1f}%")

# ── 6. Choose Best Model & Save ───────────────────────────────────────────────
best_model = rf if rf_acc >= lr_acc else lr
best_name  = "Random Forest" if rf_acc >= lr_acc else "Logistic Regression"
print(f"\nSaving best model ({best_name}) as model.pkl ...")

with open("model.pkl", "wb") as f:
    pickle.dump(best_model, f)

print("model.pkl saved successfully!")
print("\nDone. Run  `streamlit run app.py`  to launch the prediction app.")

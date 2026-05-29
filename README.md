# 🏏 Match Outcome Prediction

A beginner-friendly Machine Learning project that predicts cricket match outcomes
using Logistic Regression and Random Forest.

---

## 📁 Project Structure

```
match-outcome-prediction/
│
├── data/
│   └── sample.csv       # Synthetic dataset (30 rows)
│
├── model.py             # Train models, print accuracy, save model.pkl
├── app.py               # Streamlit prediction app
└── README.md
```

---

## ⚙️ Setup

### 1. Install dependencies

```bash
pip install pandas scikit-learn streamlit
```

### 2. Train the model

Run this once to generate `model.pkl`:

```bash
python model.py
```

You will see accuracy for both models printed in the terminal.

### 3. Launch the app

```bash
streamlit run app.py
```

The app opens in your browser at `http://localhost:8501`.

---

## 📊 Dataset Columns

| Column           | Description                          |
|------------------|--------------------------------------|
| `team1_score`    | Runs scored by Team 1                |
| `team2_score`    | Runs scored by Team 2 at this point  |
| `overs_completed`| Overs bowled so far                  |
| `wickets_lost`   | Wickets lost by batting team         |
| `target`         | Runs required to win                 |
| `result`         | 1 = Team 1 wins, 0 = Team 1 loses   |

---

## 🧠 Models Used

- **Logistic Regression** — simple, fast, interpretable
- **Random Forest** — ensemble method, usually more accurate

The best model is automatically saved as `model.pkl`.

---

## 🚀 How to Use the App

1. Enter the current match stats in the form
2. Click **Predict Outcome**
3. See the prediction and win probability

---

*Built by Deepesh M — B.Tech CSE (AIML), PES University*

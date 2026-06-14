# 🏠 Estimate — House Price Predictor (Flask Web App)

![Python](https://img.shields.io/badge/Python-3.8+-blue?style=for-the-badge&logo=python)
![Flask](https://img.shields.io/badge/Flask-Web%20App-black?style=for-the-badge&logo=flask)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-orange?style=for-the-badge&logo=scikit-learn)

A **live, deployable ML web application** — users enter property details on a form and instantly get a predicted price, computed by a trained Gradient Boosting model running on the Flask backend.

This is the **Level 2** version of the [House Price Prediction notebook project](../house_price_prediction): instead of just showing graphs in a notebook, the model is saved (`.pkl`), loaded into a Flask server, and served through a real web interface.

---

## 🎯 What it does

1. User fills in: area, bedrooms, bathrooms, floors, age, garage, location, condition
2. Clicks **"Compute estimate"**
3. Flask backend loads the pre-trained model + scaler, encodes the inputs, and predicts
4. Estimated price is displayed instantly on the page

---

## 🖥️ Tech Stack

| Layer | Technology |
|-------|------------|
| Backend | Python, Flask |
| ML Model | Gradient Boosting Regressor (Scikit-learn) |
| Frontend | HTML, CSS (custom — no framework) |
| Model Storage | Pickle (`.pkl`) |

---

## 📁 Project Structure

```
house_price_webapp/
├── app.py                  ← Flask application (routes + prediction logic)
├── train_model.py          ← Trains model and saves .pkl files
├── requirements.txt
├── model/
│   ├── house_price_model.pkl
│   ├── scaler.pkl
│   └── housing_data.csv
├── templates/
│   └── index.html          ← Main page (form + result)
└── static/
    └── style.css            ← Blueprint-themed styling
```

---

## 🚀 How to Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. (Optional) Retrain the model
The `.pkl` files are already included, but you can regenerate them:
```bash
python train_model.py
```

### 3. Run the Flask app
```bash
python app.py
```

### 4. Open in browser
```
http://127.0.0.1:5000
```

---

## 🔌 API Endpoint (Bonus)

A JSON API is also available for programmatic access:

```bash
POST /api/predict
Content-Type: application/json

{
  "area": 2500,
  "bedrooms": 3,
  "bathrooms": 2,
  "floors": 2,
  "age": 5,
  "garage": 1,
  "location": "Urban",
  "condition": "Excellent"
}
```

**Response:**
```json
{
  "success": true,
  "predicted_price": 712138.0,
  "formatted_price": "₹ 712,138"
}
```

---

## 🌐 Deployment

This app can be deployed for free on:

- **Render** — connect GitHub repo, set build command `pip install -r requirements.txt`, start command `python app.py`
- **Railway** — auto-detects Flask apps
- **PythonAnywhere** — good for beginners

---

## 👤 Author

**Mohammad Sheran Asgar**
B.Tech CSE | NIET Greater Noida

---

## 📄 License
MIT License

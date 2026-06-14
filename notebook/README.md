# 🏠 House Price Prediction System

![Python](https://img.shields.io/badge/Python-3.8+-blue?style=for-the-badge&logo=python)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-orange?style=for-the-badge&logo=scikit-learn)
![Pandas](https://img.shields.io/badge/Pandas-Data-green?style=for-the-badge&logo=pandas)
![Status](https://img.shields.io/badge/Status-Completed-brightgreen?style=for-the-badge)

A complete end-to-end Machine Learning project to predict house prices based on key property features. Includes data generation, EDA with visualizations, preprocessing, multiple ML models, and a live prediction demo.

---

## 📌 Project Overview

| Detail | Info |
|--------|------|
| **Type** | Supervised ML — Regression |
| **Dataset** | Synthetic (1000 records, 9 features) |
| **Best Model** | Gradient Boosting Regressor |
| **Best R² Score** | ~0.96+ |
| **Tech Stack** | Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn |

---

## 🎯 Features Used

| Feature | Description |
|---------|-------------|
| `Area_sqft` | Total area of the house in square feet |
| `Bedrooms` | Number of bedrooms (1–5) |
| `Bathrooms` | Number of bathrooms (1–3) |
| `Floors` | Number of floors |
| `Age_years` | Age of the house in years |
| `Garage` | Number of garage spaces |
| `Location` | Urban / Suburban / Rural |
| `Condition` | Excellent / Good / Fair / Poor |
| `Price` | 🎯 **Target Variable** |

---

## 🔍 EDA Highlights

- **Price Distribution** — Right-skewed; log transformation applied for analysis
- **Location Impact** — Urban properties are ~2.5× more expensive than Rural
- **Area Correlation** — Strongest positive correlation with price
- **Condition Premium** — Excellent condition homes command ~30% higher price
- **Age Effect** — Houses older than 30 years show a consistent price decline

---

## 🤖 Models Trained & Evaluated

| Model | MAE | RMSE | R² Score |
|-------|-----|------|----------|
| Linear Regression | ~$45,000 | ~$60,000 | ~0.87 |
| Ridge Regression | ~$45,000 | ~$60,000 | ~0.87 |
| Lasso Regression | ~$46,000 | ~$61,000 | ~0.86 |
| Decision Tree | ~$32,000 | ~$47,000 | ~0.92 |
| Random Forest | ~$22,000 | ~$33,000 | ~0.96 |
| **Gradient Boosting** | **~$20,000** | **~$30,000** | **~0.97** |

> Evaluation: **5-Fold Cross Validation** + Test set metrics (MAE, RMSE, R²)

---

## 📊 Visualizations Generated

- `plot_price_distribution.png` — Price distribution (normal + log-transformed)
- `plot_area_bedrooms.png` — Area vs Price scatter + Avg price by bedrooms
- `plot_location_condition.png` — Boxplot by location + Condition comparison
- `plot_correlation_heatmap.png` — Feature correlation heatmap
- `plot_age_vs_price.png` — House age vs price with trend line
- `plot_model_comparison.png` — All models: R² and MAE comparison
- `plot_actual_vs_predicted.png` — Best model: Actual vs Predicted + Residuals
- `plot_feature_importance.png` — Random Forest feature importance

---

## 🚀 Getting Started

### Prerequisites
```bash
pip install -r requirements.txt
```

### Run the Project
```bash
jupyter notebook house_price_prediction.ipynb
```

### Run all cells → You'll get:
1. Dataset generated & saved as `housing_data.csv`
2. All EDA plots displayed inline
3. All 6 models trained with metrics
4. Best model identified
5. Live price predictions

---

## 🔮 Live Prediction Demo

```python
predict_price(
    area=2500,
    bedrooms=3,
    bathrooms=2,
    floors=2,
    age=5,
    garage=1,
    location='Urban',
    condition='Excellent'
)
# Output: Predicted Price: $4,87,000
```

---

## 📁 Project Structure

```
house_price_prediction/
├── house_price_prediction.ipynb   ← Main notebook (run this)
├── housing_data.csv               ← Auto-generated dataset
├── requirements.txt               ← Dependencies
├── README.md                      ← You are here
├── report.md                      ← Detailed project report
└── plots/
    ├── plot_price_distribution.png
    ├── plot_correlation_heatmap.png
    ├── plot_model_comparison.png
    └── ... (8 plots total)
```

---

## 🧠 Key Learnings

- Feature engineering with Label Encoding for categorical variables
- Importance of StandardScaler before Linear/Ridge/Lasso models
- Ensemble methods (Random Forest, Gradient Boosting) significantly outperform linear models
- Cross-validation prevents overfitting evaluation
- Residual analysis helps verify model assumptions

---

## 👤 Author

**Mohammad Sheran Asgar**  
B.Tech CSE | NIET Greater Noida  
[GitHub](https://github.com/) | [LinkedIn](https://linkedin.com/)

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).

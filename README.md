# 📊 California Housing Price Prediction

## Overview
This project demonstrates a complete **Machine Learning workflow** on the California Housing dataset. It covers:

- Data loading and exploration (EDA)  
- Data preprocessing and feature scaling  
- Model training with **Linear Regression**  
- Model evaluation using MAE, RMSE, and R²  
- Reporting results via visualizations and a Jupyter Notebook  

The goal is to provide a reproducible, end-to-end ML project suitable for portfolios.

---

## Dataset
The project uses the **California Housing dataset** from `scikit-learn`.

- 8 input features including:
  - `MedInc` – Median income
  - `HouseAge` – Median house age
  - `AveRooms` – Average number of rooms
  - `AveBedrms` – Average bedrooms
  - `Population` – Population of the block
  - `AveOccup` – Average occupants per household
  - `Latitude` and `Longitude` – Geolocation
- Target variable: `MedHouseVal` – Median house value in $100,000s

---

## Project Structure
california_housing_ml/
│
├── notebook.ipynb # Jupyter Notebook with full workflow
├── linear_regression_california.pkl # Saved trained model
├── scaler_california.pkl # Saved StandardScaler
├── generate_readme.py # Optional: script to generate README
├── requirements.txt # Required Python packages
└── README.md # Project description


---

## Key Steps

### 1. Data Loading
```python
from sklearn.datasets import fetch_california_housing

# Load the dataset
california = fetch_california_housing(as_frame=True)
df = california.frame

# House Price Prediction using XGBoost

A machine learning project that predicts residential property prices using the **King County House Sales** dataset and **XGBoost Regressor**.

![Python](https://img.shields.io/badge/Python-3.x-blue)
![XGBoost](https://img.shields.io/badge/ML-XGBoost-orange)
![Scikit-learn](https://img.shields.io/badge/ML-Scikit--learn-red)
![License](https://img.shields.io/badge/License-MIT-green)

---

## Project Overview

This project walks through exploratory data analysis, feature engineering, outlier detection and filtering, and regression modeling to estimate house prices from structural and property attributes.

---

## Workflow & Key Steps

### 1. Exploratory Data Analysis (EDA)
- Loaded the dataset: **21,613 rows** and **21 columns**
- Verified the absence of missing values or fully duplicated rows
- Visualized the **price distribution** (histogram with KDE)
- Analyzed the relationship between price and **house grade** and **condition** (boxplots)
- Built a **correlation heatmap** for all numeric features

### 2. Feature Engineering
- Converted `date` to datetime format
- Derived `house_age` = sale year (`date`) − construction year (`yr_built`)
- Created a binary feature `is_renovated` from `yr_renovated` (1 if renovated, 0 otherwise)

### 3. Data Cleaning & Outlier Filtering
- Dropped `id`, `date`, and `zipcode` to form `df_processed`
- Detected **4 duplicate rows** in `df_processed`
- Visualized outliers with boxplots for multiple features: `price`, `bedrooms`, `bathrooms`, `sqft_living`, `sqft_lot`, `grade`, `sqft_above`, `sqft_basement`, `yr_renovated`, `sqft_living15`, `sqft_lot15`, and `house_age`
- Removed extreme price outliers using the **Interquartile Range (IQR)** method
  - Rows before filtering: **21,613** → Rows after filtering: **20,467**

### 4. Modeling & Evaluation
- Applied a **log transformation** to the target variable (`np.log1p`)
- Split the data (80% train / 20% test, `random_state=42`)
- Trained an `XGBRegressor` model (`n_estimators=100`, `learning_rate=0.1`)
- Evaluated predictions using regression metrics: **R² Score** and **MAE**
- Visualized the **top 10 features** affecting house price with XGBoost feature importance

### Model Results

| Metric | Value |
|--------|-------|
| R² Score | **90.14%** |
| MAE | **$63,822.84** |

---

## Tech Stack

| Category | Tools |
|----------|-------|
| Language & Data | Python, NumPy, Pandas |
| Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn, XGBoost |

---

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/fatmadonia204-byte/house-price-prediction.git
cd house-price-prediction
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the notebook

Open the notebook in **Jupyter Notebook** or **Google Colab** and execute all cells in order.

> **Note:** Make sure the dataset file (`kc_house_data.csv`) is uploaded to your working environment before running the notebook.

---

## Project Structure

```
house-price-prediction/
├── House_Price_Prediction.ipynb   # Main notebook (EDA + modeling)
├── kc_house_data.csv              # King County House Sales dataset
├── requirements.txt               # Python dependencies
└── README.md                      # Project documentation
```

---

## License

This project is licensed under the [MIT License](LICENSE).

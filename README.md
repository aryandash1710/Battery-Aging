# Battery Aging and Remaining Useful Life (RUL) Prediction

## Overview

This project focuses on predicting the **Remaining Useful Life (RUL)** of batteries using historical battery aging data and machine learning regression models.

The objective is to estimate how much useful life a battery has remaining based on its observed characteristics and aging behaviour. The project also includes an interactive Streamlit dashboard for model training, comparison, and RUL prediction.

## Objectives

- Analyse battery aging data and identify relevant features.
- Preprocess the dataset for machine learning.
- Train and compare multiple regression models.
- Evaluate models using cross-validation and regression metrics.
- Select a suitable model using a cross-validation-based selection strategy.
- Provide an interactive interface for exploring predictions.

## Methodology

The project follows the following workflow:

1. **Data Preparation:** Load the battery dataset, clean the data, and prepare relevant features.
2. **Feature Engineering:** Generate the RUL target and prepare input features for regression.
3. **Model Training:** Train multiple candidate regression models.
4. **Model Evaluation:** Compare models using cross-validation MAE, test MAE, RMSE, and R².
5. **Model Selection:** Use a one-standard-error-based selection strategy to choose a suitable model while considering prediction error and model simplicity.
6. **Prediction:** Use the selected model to estimate battery Remaining Useful Life.
7. **Visualization:** Display model comparisons and predictions through an interactive Streamlit dashboard.

## Model Evaluation

The project uses the following evaluation metrics:

| Metric | Purpose |
|---|---|
| MAE | Measures average absolute prediction error. |
| RMSE | Penalizes larger prediction errors. |
| R² Score | Measures how well the model explains target variability. |
| Cross-validation MAE | Evaluates model performance across multiple data splits. |

Model selection considers both cross-validation performance and the standard error of the estimated MAE.

## Dashboard

The Streamlit dashboard provides:

- Battery dataset exploration.
- Model training and comparison.
- Regression performance metrics.
- Remaining Useful Life predictions.
- Interactive visualizations using Plotly.

## Tech Stack

- **Language:** Python
- **Data Processing:** Pandas, NumPy
- **Machine Learning:** Scikit-learn
- **Model Persistence:** Joblib
- **Dashboard:** Streamlit
- **Visualization:** Plotly

## Project Structure

```text
Battery-Aging/
│
├── Battery Data.csv
├── rul_pipeline.py
├── app.py
├── requirements.txt
└── README.md
```

## Installation and Setup

**1. Clone the repository**

```bash
git clone <repository-url>
cd Battery-Aging
```

**2. Create a virtual environment**

```bash
python -m venv venv
```

**3. Activate the environment**

Windows:

```bash
venv\Scripts\activate
```

**4. Install dependencies**

```bash
pip install -r requirements.txt
```

**5. Run the dashboard**

```bash
streamlit run app.py
```

## Future Improvements

- Explore more advanced regression and ensemble models.
- Improve feature engineering for battery degradation patterns.
- Evaluate generalization on independent battery datasets.
- Investigate prediction uncertainty.
- Explore deployment of the prediction pipeline as an API.

## Disclaimer

This project is developed for machine learning experimentation and educational purposes. Predictions should not be treated as direct replacements for professional battery health assessment or safety evaluations.

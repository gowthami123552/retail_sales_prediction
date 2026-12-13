# Retail Sales Prediction Using Machine Learning

## Project Overview

Retail Sales Prediction is a machine learning regression project designed to predict sales amounts using historical retail sales data.

The project focuses on data preprocessing, exploratory data analysis, feature engineering, model training, evaluation, and hyperparameter tuning. The trained model is integrated into a Streamlit web application to make sales predictions through a user-friendly interface.

## Objectives

- Analyze historical retail sales data.
- Perform data cleaning and preprocessing.
- Handle missing values and duplicate records.
- Apply feature engineering and categorical encoding.
- Train and compare multiple regression algorithms.
- Evaluate model performance using regression metrics.
- Improve model performance through cross-validation and hyperparameter tuning.
- Deploy the trained model using Streamlit.

## Technologies Used

- **Programming Language:** Python
- **Data Analysis:** Pandas, NumPy
- **Data Visualization:** Matplotlib, Seaborn
- **Machine Learning:** Scikit-learn
- **Model Serialization:** Joblib
- **Web Application:** Streamlit
- **Development Environment:** Jupyter Notebook

## Machine Learning Algorithms

The following regression algorithms are evaluated:

- Linear Regression
- Ridge Regression
- Lasso Regression
- Decision Tree Regressor

## Project Workflow

1. Dataset collection and loading
2. Data exploration and analysis
3. Data cleaning and preprocessing
4. Feature engineering
5. Train-test splitting
6. Numerical and categorical feature preprocessing
7. Model training and comparison
8. Cross-validation
9. Hyperparameter tuning
10. Model evaluation
11. Model saving using Joblib
12. Streamlit application development

## Model Evaluation Metrics

The models are evaluated using:

- **MAE (Mean Absolute Error):** Measures the average absolute prediction error.
- **RMSE (Root Mean Squared Error):** Measures prediction error while penalizing larger errors.
- **R² Score:** Measures how much variation in the target variable is explained by the model.

## Project Structure

```text
Retail_Sales_Prediction/
│
├── train.ipynb
├── app.py
├── retail_sales_pipeline.pkl
├── requirements.txt
└── README.md
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate to the Project Directory

```bash
cd Retail_Sales_Prediction
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit Application

```bash
streamlit run app.py
```

## Application

The Streamlit application allows users to enter sales-related information and receive predicted sales amounts from the trained machine learning model.

## Future Enhancements

- Improve prediction accuracy through additional feature engineering.
- Explore additional regression algorithms.
- Add interactive sales data visualizations.
- Enhance the Streamlit dashboard.
- Integrate real-time retail sales data.

## Author

**Gowthami**

Machine Learning | Python | Data Science

## License

This project is intended for educational and portfolio purposes.

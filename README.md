# Customer Churn Analysis for Subscription-Based Services

This project focuses on building and evaluating machine learning models to predict customer churn for a subscription-based service, using a Telco customer churn dataset. The primary goal is to identify customers at risk of churning so that targeted retention strategies can be applied.

## Project Summary

The project walks through a complete machine learning workflow:
1.  **Data Loading and Preprocessing:** The Telco churn dataset is loaded, cleaned, and preprocessed for modeling. Categorical features are one-hot encoded.
2.  **Exploratory Modeling:** A baseline Logistic Regression model is built.
3.  **Model Refinement:** We then build two more models (a balanced Logistic Regression and a Random Forest) to handle the dataset's class imbalance.
4.  **Hyperparameter Tuning:** `GridSearchCV` is used to find the optimal parameters for the best-performing model.
5.  **Final Model Evaluation:** An XGBoost classifier is trained and compared against the best Logistic Regression model to confirm our choice.

## Key Results

After several iterations, the **Tuned Logistic Regression** model was selected as the best model for this business case. While not the highest in pure accuracy, it provides the best balance and excels at the primary goal: identifying the maximum number of at-risk customers.

**Final Model Performance (Tuned Logistic Regression):**
- **Accuracy:** 73.8%
- **ROC AUC Score:** **84.0%**
- **Churn Class Recall:** **79%**
- **Churn Class Precision:** 50%

This model correctly identifies 79% of all customers who are actually about to churn, making it a valuable tool for a customer retention team.

## Technologies Used
- Python
- Pandas
- Scikit-learn
- XGBoost

## Installation & Setup

To run this project locally, follow these steps:

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/HarshaVardhanReddyKoppula/-Customer-Churn-Analysis-for-Subscription-Based-Services.git
    ```
2.  **Navigate to the project directory:**
    ```bash
    cd -Customer-Churn-Analysis-for-Subscription-Based-Services
    ```
3.  **Install the required libraries:**
    ```bash
    pip install -r requirements.txt
    ```

## Usage

Once the setup is complete, you can run the analysis script directly from your terminal:

```bash
python churn_analysis.py
```

The script will download the data, train the models, and print the final evaluation reports to your console.

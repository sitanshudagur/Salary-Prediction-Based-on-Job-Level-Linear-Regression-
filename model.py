# Salary Prediction using Linear Regression

import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error


# Load dataset
def load_data(path):
    data = pd.read_csv(path)
    return data


# Prepare features
def prepare_data(data):
    X = data[['Level']]
    y = data['Salary']
    return X, y


# Train model
def train_model(X_train, y_train):
    model = LinearRegression()
    model.fit(X_train, y_train)
    return model


# Evaluate model
def evaluate_model(y_test, y_pred):
    r2 = r2_score(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, y_pred)

    return r2, mse, rmse, mae


def main():
    # Step 1: Load data
    data = load_data('data/Position_Salaries.csv')

    # Step 2: Prepare data
    X, y = prepare_data(data)

    # Step 3: Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Step 4: Train model
    model = train_model(X_train, y_train)

    # Step 5: Prediction
    y_pred = model.predict(X_test)

    # Step 6: Evaluation
    r2, mse, rmse, mae = evaluate_model(y_test, y_pred)

    # Step 7: Output
    print("\nModel Details:")
    print("Coefficient:", model.coef_[0])
    print("Intercept:", model.intercept_)

    print("\nPredictions:", y_pred)

    print("\nPerformance Metrics:")
    print("R2 Score:", r2)
    print("MSE:", mse)
    print("RMSE:", rmse)
    print("MAE:", mae)


if __name__ == "__main__":
    main()
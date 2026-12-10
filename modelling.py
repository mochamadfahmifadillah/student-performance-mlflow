
import argparse
import os

import mlflow
import mlflow.sklearn
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


parser = argparse.ArgumentParser()
parser.add_argument(
    "--data_path",
    type=str,
    default="student_performance_preprocessing.csv"
)
args = parser.parse_args()

# Memuat dataset hasil preprocessing
df = pd.read_csv(args.data_path)

# Memisahkan fitur dan target
X = df.drop(columns=["G3"])
y = df["G3"]

# Membagi dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Mengatur MLflow
# Tracking URI diatur melalui environment variable
mlflow.set_experiment("Student Performance Prediction")

# Membuat dan melatih model
with mlflow.start_run(run_name="Random Forest MLflow Project"):

    model = RandomForestRegressor(
        n_estimators=100,
        random_state=42
    )

    model.fit(X_train, y_train)

    # Prediksi
    y_pred = model.predict(X_test)

    # Evaluasi
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    # Mencatat parameter dan metrik
    mlflow.log_param("n_estimators", 100)
    mlflow.log_param("random_state", 42)

    mlflow.log_metric("MAE", mae)
    mlflow.log_metric("RMSE", rmse)
    mlflow.log_metric("R2", r2)

    # Menyimpan model
    mlflow.sklearn.log_model(
        sk_model=model,
        name="random_forest_model",
        serialization_format="pickle"
    )

    print("MAE:", mae)
    print("RMSE:", rmse)
    print("R2 Score:", r2)

print("Training dan logging MLflow selesai.")

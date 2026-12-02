import joblib
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


housing = fetch_california_housing(as_frame=True)
X = housing.data
y = housing.frame["MedHouseVal"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
)


def create_pipeline(regressor):
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("regressor", regressor),
        ]
    )


models = {
    "LinearRegression": LinearRegression(),
    "Ridge": Ridge(),
    "HistGradientBoostingRegressor": HistGradientBoostingRegressor(
        random_state=42
    ),
}

results = []
for name, regressor in models.items():
    pipeline = create_pipeline(regressor)
    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)
    result = {
        "name": name,
        "model": pipeline,
        "r2_score": r2_score(y_test, predictions),
        "rmse": np.sqrt(mean_squared_error(y_test, predictions)),
    }
    results.append(result)

print("Baseline model results:")
print(
    pd.DataFrame(
        [
            {
                "model": result["name"],
                "r2_score": result["r2_score"],
                "rmse": result["rmse"],
            }
            for result in results
        ]
    ).to_string(index=False)
)

hist_gradient_pipeline = create_pipeline(
    HistGradientBoostingRegressor(random_state=42)
)
param_grid = {
    "regressor__learning_rate": [0.05, 0.1],
    "regressor__max_iter": [100, 200],
    "regressor__max_depth": [None, 5, 10],
}
grid_search = GridSearchCV(
    estimator=hist_gradient_pipeline,
    param_grid=param_grid,
    cv=5,
    scoring="r2",
    n_jobs=-1,
)
grid_search.fit(X_train, y_train)

tuned_predictions = grid_search.best_estimator_.predict(X_test)
tuned_result = {
    "name": "Tuned HistGradientBoostingRegressor",
    "model": grid_search.best_estimator_,
    "r2_score": r2_score(y_test, tuned_predictions),
    "rmse": np.sqrt(mean_squared_error(y_test, tuned_predictions)),
}
results.append(tuned_result)

print("\nGrid search best parameters:")
print(grid_search.best_params_)
print("\nTuned model evaluation:")
print(
    f"R2: {tuned_result['r2_score']:.4f} | "
    f"RMSE: {tuned_result['rmse']:.4f}"
)

best_result = max(results, key=lambda result: result["r2_score"])
model_artifact = {
    "model": best_result["model"],
    "feature_names": X.columns.tolist(),
    "mean_price": float(y_train.mean()),
    "q25_price": float(y_train.quantile(0.25)),
    "q75_price": float(y_train.quantile(0.75)),
    "r2_score": float(best_result["r2_score"]),
}
joblib.dump(model_artifact, "housing_model.joblib")

print(f"\nBest model: {best_result['name']}")
print(f"Saved model artifact to housing_model.joblib (R2: {best_result['r2_score']:.4f})")
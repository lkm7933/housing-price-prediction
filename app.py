import sklearn
from sklearn.datasets import fetch_california_housing
housing = fetch_california_housing(as_frame=True)
print('sklearn:', sklearn.__version__)
print('features:', housing.data.columns.tolist())
print(housing.data.agg(['min', 'max']).to_string())
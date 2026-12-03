import pandas as pd
from sklearn.datasets import fetch_california_housing


housing = fetch_california_housing(as_frame=True)
data = housing.frame
target = "MedHouseVal"

print(f"데이터 크기: {data.shape[0]}행 × {data.shape[1]}열")

print("\n변수별 결측치 개수:")
print(data.isna().sum().to_string())

print("\n변수별 기초 통계:")
statistics = data.agg(["mean", "median", "min", "max"]).T
statistics.columns = ["평균", "중앙값", "최솟값", "최댓값"]
print(statistics.to_string())

print(f"\n{target}과 각 입력 변수의 상관계수:")
correlations = data.drop(columns=target).corrwith(data[target])
print(correlations.sort_values(ascending=False).to_string())

over_500k_count = int((data[target] >= 5.0).sum())
print(f"\n집값이 50만 달러 이상인 데이터 개수: {over_500k_count}")
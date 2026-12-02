import math
from pathlib import Path

import joblib
import pandas as pd


FEATURE_RANGES = {
    "MedInc": (0.4999, 15.0001),
    "HouseAge": (1.0, 52.0),
    "AveRooms": (0.8461538462, 141.9090909091),
    "AveBedrms": (0.3333333333, 34.0666666667),
    "Population": (3.0, 35682.0),
    "AveOccup": (0.6923076923, 1243.3333333333),
    "Latitude": (32.54, 41.95),
    "Longitude": (-124.35, -114.31),
}

FEATURE_GUIDES = {
    "MedInc": {
        "label": "중위 소득",
        "description": "해당 지역 가구의 중위 소득",
        "unit": "만 달러",
        "example": 4.5,
    },
    "HouseAge": {
        "label": "주택 연식",
        "description": "해당 지역 주택 연식의 중앙값",
        "unit": "년",
        "example": 25.0,
    },
    "AveRooms": {
        "label": "가구당 평균 방 수",
        "description": "가구 하나당 평균 방 개수",
        "unit": "개",
        "example": 5.0,
    },
    "AveBedrms": {
        "label": "가구당 평균 침실 수",
        "description": "가구 하나당 평균 침실 개수",
        "unit": "개",
        "example": 1.0,
    },
    "Population": {
        "label": "지역 인구",
        "description": "해당 블록 그룹에 거주하는 인구",
        "unit": "명",
        "example": 1000.0,
    },
    "AveOccup": {
        "label": "가구당 평균 거주 인원",
        "description": "가구 하나당 평균 거주자 수",
        "unit": "명",
        "example": 3.0,
    },
    "Latitude": {
        "label": "위도",
        "description": "지역의 지리적 위도",
        "unit": "도",
        "example": 34.05,
    },
    "Longitude": {
        "label": "경도",
        "description": "지역의 지리적 경도",
        "unit": "도",
        "example": -118.25,
    },
}


def load_model_artifact():
    artifact_path = Path(__file__).with_name("housing_model.joblib")
    if not artifact_path.is_file():
        raise FileNotFoundError(
            f"모델 파일을 찾을 수 없습니다: {artifact_path}. "
            "먼저 model.py를 실행해 모델을 저장하세요."
        )

    artifact = joblib.load(artifact_path)
    if not isinstance(artifact, dict):
        raise ValueError("housing_model.joblib 형식이 올바르지 않습니다.")

    model = artifact.get("model")
    feature_names = artifact.get("feature_names")
    if not callable(getattr(model, "predict", None)):
        raise ValueError("저장된 아티팩트에 예측 가능한 모델이 없습니다.")
    if (
        not isinstance(feature_names, list)
        or len(feature_names) != 8
        or len(set(feature_names)) != 8
        or any(name not in FEATURE_RANGES for name in feature_names)
    ):
        raise ValueError("저장된 피처 목록이 캘리포니아 주택 데이터와 맞지 않습니다.")

    return model, feature_names


def read_feature_value(feature_name):
    lower_bound, upper_bound = FEATURE_RANGES[feature_name]
    guide = FEATURE_GUIDES[feature_name]
    example = guide["example"]

    while True:
        raw_value = input(
            f"\n{guide['label']} ({feature_name})\n"
            f"  설명: {guide['description']}\n"
            f"  단위: {guide['unit']} | 예시: {example:g}\n"
            f"  입력 범위: {lower_bound:g} ~ {upper_bound:g}"
            f" (Enter를 누르면 예시값 {example:g} 사용): "
        ).strip()

        if raw_value:
            try:
                value = float(raw_value)
            except ValueError:
                print("숫자로 입력하거나 Enter를 눌러 예시값을 사용해 주세요.")
                continue
        else:
            value = example
            print(f"예시값 {value:g}을 사용합니다.")

        if not math.isfinite(value):
            print("NaN이나 무한대가 아닌 유한한 숫자를 입력해 주세요.")
            continue
        if not lower_bound <= value <= upper_bound:
            print(
                f"허용 범위를 벗어났습니다. "
                f"{lower_bound}부터 {upper_bound} 사이로 입력해 주세요."
            )
            continue

        return value


def main():
    model, feature_names = load_model_artifact()
    print("캘리포니아 주택 가격 예측을 위해 8개 피처를 입력하세요.")

    values = {
        feature_name: read_feature_value(feature_name)
        for feature_name in feature_names
    }
    input_data = pd.DataFrame([values], columns=feature_names)
    predicted_value = float(model.predict(input_data)[0])

    print(f"\n예상 MedHouseVal: {predicted_value:.3f} (단위: $100,000)")
    print(f"예상 주택 가격: ${predicted_value * 100_000:,.2f}")


if __name__ == "__main__":
    main()
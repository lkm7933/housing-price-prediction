import math
from bisect import bisect_right
from pathlib import Path

import joblib
import pandas as pd
from sklearn.datasets import fetch_california_housing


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
        "description": "동네 한 구역(소규모 조사구역)에 사는 한 집(세대)의 중위 소득",
        "unit": "만 달러",
        "example": 4.5,
    },
    "HouseAge": {
        "label": "주택 연식",
        "description": "동네 한 구역(소규모 조사구역) 안 주택 연식의 중앙값",
        "unit": "년",
        "example": 25.0,
    },
    "AveRooms": {
        "label": "집 한 채당 평균 방 수",
        "description": "동네 한 구역(소규모 조사구역)에서 집 한 채당 평균 방 개수",
        "unit": "개",
        "example": 5.0,
    },
    "AveBedrms": {
        "label": "집 한 채당 평균 침실 수",
        "description": "동네 한 구역(소규모 조사구역)에서 집 한 채당 평균 침실 개수",
        "unit": "개",
        "example": 1.0,
    },
    "Population": {
        "label": "지역 인구",
        "description": "동네 한 구역(소규모 조사구역)에 사는 사람 수",
        "unit": "명",
        "example": 1000.0,
    },
    "AveOccup": {
        "label": "집 한 채당 평균 거주 인원",
        "description": (
            "본인 집의 인원수가 아니라, 이 동네 한 집(세대)당 평균 거주 인원을 입력하세요"
            "(동네 총인구 ÷ 집 수로 구하며, 기숙사·시설 등이 있으면 평균이 커질 수 있음)"
        ),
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

    return model, feature_names, artifact


def load_price_statistics(artifact, target):
    dataset_statistics = {
        "mean": float(target.mean()),
        "median": float(target.median()),
        "q25": float(target.quantile(0.25)),
        "q75": float(target.quantile(0.75)),
    }
    statistic_keys = {
        "mean": ("mean_price", "mean"),
        "median": ("median_price", "median"),
        "q25": ("q25_price", "q25"),
        "q75": ("q75_price", "q75"),
    }
    statistics = {}

    for statistic_name, keys in statistic_keys.items():
        value = next((artifact[key] for key in keys if key in artifact), None)
        if value is None:
            break
        try:
            value = float(value)
        except (TypeError, ValueError):
            break
        if not math.isfinite(value) or value < 0:
            break
        statistics[statistic_name] = value

    if (
        len(statistics) == 4
        and statistics["mean"] > 0
        and statistics["q25"] <= statistics["median"] <= statistics["q75"]
        and all(
            math.isclose(
                statistics[name],
                dataset_statistics[name],
                rel_tol=1e-6,
                abs_tol=1e-8,
            )
            for name in dataset_statistics
        )
    ):
        return statistics

    print(
        "저장된 전체 데이터셋 통계가 없거나 유효하지 않아 "
        "캘리포니아 주택 데이터셋에서 계산합니다."
    )
    return dataset_statistics


def get_characteristic_group_summary(reference_frame, feature_name, value):
    feature_values = reference_frame[feature_name]
    thresholds = sorted(
        set(
            float(threshold)
            for threshold in feature_values.quantile(
                [0.25, 0.5, 0.75]
            ).tolist()
        )
    )
    group_index = bisect_right(thresholds, value)
    group_ids = feature_values.map(
        lambda feature_value: bisect_right(thresholds, feature_value)
    )
    group_mask = group_ids == group_index
    group_prices = reference_frame.loc[group_mask, "MedHouseVal"]
    group_count = int(group_mask.sum())

    if len(thresholds) == 3:
        group_labels = ("하위 25%", "25~50%", "50~75%", "상위 25%")
        group_label = group_labels[group_index]
    else:
        group_label = f"분위 구간 {group_index + 1}/{len(thresholds) + 1}"

    return group_label, float(group_prices.mean()), group_count


def display_price_comparison(
    predicted_value,
    statistics,
    reference_frame,
    feature_values,
):
    target = reference_frame["MedHouseVal"]
    if predicted_value > statistics["q75"]:
        price_position = "상위 25% 초과"
    elif predicted_value < statistics["q25"]:
        price_position = "하위 25% 미만"
    else:
        price_position = "25~75% 중간 구간"

    percentile = float((target <= predicted_value).mean() * 100)

    print("\n캘리포니아 주택 데이터셋 기준 비교")
    print(f"가격대 위치 (전체 가격 분포에서의 구간): {price_position}")
    print(
        "  상위 25% 초과는 비싼 쪽 4분의 1보다 높고, "
        "하위 25% 미만은 저렴한 쪽 4분의 1보다 낮다는 뜻입니다."
    )
    print("  25~75% 중간 구간은 전체 데이터의 가운데 절반에 해당합니다.")
    print(
        f"백분위 (이 예측값 이하인 데이터 비율): "
        f"약 {percentile:.1f}%"
    )
    print(
        f"평균 (전체 집값의 합 ÷ 데이터 건수): "
        f"${statistics['mean'] * 100_000:,.2f}"
    )
    print(
        f"중앙값 (가격순으로 놓았을 때 가운데 값): "
        f"${statistics['median'] * 100_000:,.2f}"
    )
    print(
        f"Q25 (저렴한 쪽 25%가 끝나는 경계): "
        f"${statistics['q25'] * 100_000:,.2f}"
    )
    print(
        f"Q75 (저렴한 쪽 75%가 끝나는 경계): "
        f"${statistics['q75'] * 100_000:,.2f}"
    )
    print("\n예측 집값과 각 기준값의 차이")
    print("  차이 = 예측 집값 - 기준값이며, 비율은 해당 기준값 대비입니다.")
    for label, key in (
        ("평균", "mean"),
        ("중앙값", "median"),
        ("Q25", "q25"),
        ("Q75", "q75"),
    ):
        reference_value = statistics[key]
        difference_amount = (predicted_value - reference_value) * 100_000
        difference_percent = (
            (predicted_value - reference_value) / reference_value * 100
        )
        print(
            f"{label} 대비: ${difference_amount:+,.2f} "
            f"({difference_percent:+.2f}%)"
        )

    print("\n비슷한 특성 구간의 원본 데이터 평균 집값")
    print(
        "  입력한 중위 소득·주택 연식과 같은 25% 구간에 속한 "
        "원본 데이터의 평균입니다."
    )
    for feature_name, label in (
        ("MedInc", "중위 소득"),
        ("HouseAge", "주택 연식"),
    ):
        group_label, group_mean, group_count = get_characteristic_group_summary(
            reference_frame,
            feature_name,
            feature_values[feature_name],
        )
        print(
            f"{label} {group_label}: 평균 ${group_mean * 100_000:,.2f} "
            f"(데이터 {group_count:,}건)"
        )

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


def read_bounded_input(
    label,
    description,
    unit,
    example,
    lower_bound,
    upper_bound,
    require_integer=False,
):
    while True:
        raw_value = input(
            f"\n{label}\n"
            f"  설명: {description}\n"
            f"  단위: {unit} | 예시: {example:g}\n"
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
        if require_integer and not float(value).is_integer():
            print("정수로 입력해 주세요.")
            continue
        if not lower_bound <= value <= upper_bound:
            print(
                f"허용 범위를 벗어났습니다. "
                f"{lower_bound:g}부터 {upper_bound:g} 사이로 입력해 주세요."
            )
            continue

        return int(value) if require_integer else value


def calculate_monthly_payment(loan_amount, annual_interest_rate, term_years):
    number_of_payments = term_years * 12
    monthly_interest_rate = annual_interest_rate / 100 / 12

    if monthly_interest_rate == 0:
        return loan_amount / number_of_payments

    return loan_amount * monthly_interest_rate / (
        1 - (1 + monthly_interest_rate) ** -number_of_payments
    )


def main():
    model, feature_names, artifact = load_model_artifact()
    housing = fetch_california_housing(as_frame=True)
    reference_frame = housing.frame
    price_statistics = load_price_statistics(
        artifact,
        reference_frame["MedHouseVal"],
    )
    print("캘리포니아 주택 가격 예측을 위해 8개 피처를 입력하세요.")

    values = {
        feature_name: read_feature_value(feature_name)
        for feature_name in feature_names
    }
    input_data = pd.DataFrame([values], columns=feature_names)
    predicted_value = float(model.predict(input_data)[0])
    if not math.isfinite(predicted_value) or predicted_value <= 0:
        raise ValueError("모델이 유효하지 않은 주택 가격을 예측했습니다.")

    estimated_price = predicted_value * 100_000
    print(f"\n예상 MedHouseVal: {predicted_value:.3f} (단위: $100,000)")
    print(f"예상 주택 가격: ${estimated_price:,.2f}")

    display_price_comparison(
        predicted_value,
        price_statistics,
        reference_frame,
        values,
    )

    print("\n주택담보대출 조건을 입력해 예상 월 상환액을 계산합니다.")
    ltv = read_bounded_input(
        label="LTV (주택담보대출비율)",
        description="예상 주택 가격 중 대출받을 비율입니다. 나머지는 선납금입니다.",
        unit="%",
        example=80.0,
        lower_bound=1.0,
        upper_bound=100.0,
    )
    annual_interest_rate = read_bounded_input(
        label="연 이자율",
        description="대출에 적용할 연 이자율입니다.",
        unit="%",
        example=6.5,
        lower_bound=0.0,
        upper_bound=30.0,
    )
    term_years = read_bounded_input(
        label="상환 기간",
        description="대출 원리금을 모두 갚는 데 걸리는 기간입니다.",
        unit="년",
        example=30,
        lower_bound=1,
        upper_bound=50,
        require_integer=True,
    )

    loan_amount = estimated_price * ltv / 100
    down_payment = estimated_price - loan_amount
    monthly_payment = calculate_monthly_payment(
        loan_amount,
        annual_interest_rate,
        term_years,
    )

    print("\n대출 계산 결과 (원리금 균등상환)")
    print(f"대출 원금 (LTV {ltv:g}%): ${loan_amount:,.2f}")
    print(f"선납금 ({100 - ltv:g}%): ${down_payment:,.2f}")
    print(f"연 이자율 / 상환 기간: {annual_interest_rate:g}% / {term_years}년")
    print(f"예상 월 상환액: ${monthly_payment:,.2f}")
    print("※ 세금, 주택 보험료, 대출 수수료 등은 포함하지 않은 추정치입니다.")


if __name__ == "__main__":
    main()
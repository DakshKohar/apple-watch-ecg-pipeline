from new_integration.predictor import AFibPredictor


def main() -> None:
    predictor = AFibPredictor()

    print("Model loaded successfully.")
    print(f"Model path: {predictor.model_path}")
    print("\nRequired features:")

    for index, feature in enumerate(
        predictor.required_features,
        start=1,
    ):
        print(f"{index:2}. {feature}")


if __name__ == "__main__":
    main()
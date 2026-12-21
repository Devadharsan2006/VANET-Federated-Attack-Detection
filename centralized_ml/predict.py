import joblib
import pandas as pd


MODEL_PATH = "centralized_ml/models/xgb_selected.joblib"

LABELS = {
    0: "Normal",
    1: "Malicious"
}


class VANETPredictor:

    def __init__(self):

        saved = joblib.load(MODEL_PATH)

        self.model = saved["model"]
        self.features = saved["features"]

    def predict(self, input_data):

        # Convert input into DataFrame
        df = pd.DataFrame([input_data])

        # Validate features
        missing = set(self.features) - set(df.columns)

        if missing:
            raise ValueError(
                f"Missing features: {missing}"
            )

        # Maintain training feature order
        df = df[self.features]

        # Predict
        prediction = int(self.model.predict(df)[0])

        probability = float(
            self.model.predict_proba(df)[0][1]
        )

        return {
            "prediction": prediction,
            "label": LABELS[prediction],
            "malicious_probability": probability
        }


if __name__ == "__main__":

    predictor = VANETPredictor()

    sample = {
        "speed_magnitude": 12.5,
        "heading_magnitude": 1.0,
        "acceleration_magnitude": 0.8,
        "posx": 100.0,
        "posy": 200.0,
        "hedx": 0.5,
        "hedy": 0.5,
        "spdy": 8.0,
        "spdx": 9.0,
        "aclx": 0.3,
        "acly": 0.4
    }

    result = predictor.predict(sample)

    print(result)
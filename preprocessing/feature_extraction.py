import pandas as pd
import numpy as np
import os

INPUT_PATH = "data/processed/dev_sample.csv"
OUTPUT_PATH = "data/processed/features.csv"


def extract_features(df):

    # Speed magnitude
    df["speed_magnitude"] = np.sqrt(
        df["spdx"] ** 2 + df["spdy"] ** 2
    )

    # Acceleration magnitude
    df["acceleration_magnitude"] = np.sqrt(
        df["aclx"] ** 2 + df["acly"] ** 2
    )

    # Heading magnitude
    df["heading_magnitude"] = np.sqrt(
        df["hedx"] ** 2 + df["hedy"] ** 2
    )

    return df


if __name__ == "__main__":

    df = pd.read_csv(INPUT_PATH)

    df = extract_features(df)

    os.makedirs("data/processed", exist_ok=True)

    df.to_csv(OUTPUT_PATH, index=False)

    print("Feature extraction completed!")
    print("Final shape:", df.shape)

    print("\nNew features:")
    print(df[[
        "speed_magnitude",
        "acceleration_magnitude",
        "heading_magnitude"
    ]].head())
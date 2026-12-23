import pandas as pd
import numpy as np
import os

INPUT_PATH = "data/raw/veremi_extension_simple.csv"
OUTPUT_PATH = "data/processed/temporal_features.csv"


def extract_features(df):

    df = df.copy()

    # 1. Speed magnitude
    df["speed_magnitude"] = np.sqrt(
        df["spdx"] ** 2 + df["spdy"] ** 2
    )

    # 2. Acceleration magnitude
    df["acceleration_magnitude"] = np.sqrt(
        df["aclx"] ** 2 + df["acly"] ** 2
    )

    # 3. Heading magnitude
    df["heading_magnitude"] = np.sqrt(
        df["hedx"] ** 2 + df["hedy"] ** 2
    )

    # Sort chronologically within each sender
    df = df.sort_values(
        ["sender", "sendTime", "messageID"]
    ).copy()

    # Calculate temporal features within each pseudonym
    grouped = df.groupby(["sender", "senderPseudo"], sort=False)

    # 4. Time difference
    df["time_difference"] = grouped["sendTime"].diff()

    # 5. Speed change
    df["speed_change"] = grouped["speed_magnitude"].diff()

    # 6. Acceleration change
    df["acceleration_change"] = grouped[
        "acceleration_magnitude"
    ].diff()

    # 7. Position displacement
    previous_x = grouped["posx"].shift(1)
    previous_y = grouped["posy"].shift(1)

    df["position_displacement"] = np.sqrt(
        (df["posx"] - previous_x) ** 2
        + (df["posy"] - previous_y) ** 2
    )

    # 8. Implied speed from position changes
    df["implied_speed"] = (
    df["position_displacement"] /
    df["time_difference"].replace(0, np.nan)
)

# 9. Difference between implied and reported speed
    df["speed_position_mismatch"] = abs(
    df["implied_speed"] - df["speed_magnitude"]
)

# Handle missing and infinite values
        # Handle missing and infinite values
    new_features = [
        "implied_speed",
        "speed_position_mismatch"
    ]

    df[new_features] = df[new_features].replace(
        [np.inf, -np.inf], np.nan
    )

    df[new_features] = df[new_features].fillna(0)

    temporal_columns = [
        "time_difference",
        "speed_change",
        "acceleration_change",
        "position_displacement"
    ]

    df[temporal_columns] = df[temporal_columns].fillna(0)

    return df

if __name__ == "__main__":

    print("Loading original dataset...")

    df = pd.read_csv(INPUT_PATH)

    df = extract_features(df)

    os.makedirs("data/processed", exist_ok=True)

    df.to_csv(OUTPUT_PATH, index=False)

    print("\nTemporal feature extraction completed!")
    print("Final shape:", df.shape)

    print("\nNew features:")
    print(df[[
        "time_difference",
        "speed_change",
        "acceleration_change",
        "position_displacement"
    ]].describe())

    print("\nSaved to:", OUTPUT_PATH)
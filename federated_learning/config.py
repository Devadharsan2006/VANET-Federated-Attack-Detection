from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SELECTED_FEATURES_PATH = PROJECT_ROOT / "data" / "processed" / "selected_features.csv"

SELECTED_FEATURES = [
    "speed_magnitude",
    "heading_magnitude",
    "acceleration_magnitude",
    "posx",
    "posy",
    "hedx",
    "hedy",
    "spdy",
    "spdx",
    "aclx",
    "acly",
]

LABEL_COLUMN = "binary_label"
LABEL_MAPPING = {"Normal": 0, "Attack": 1, "Fault": 1}
BINARY_LABEL_NAMES = {0: "Normal", 1: "Attack"}

DATASET_CONFIG = {
    "test_size": 0.20,
    "random_seed": 42,
    "num_clients": 4,
    "dirichlet_alpha": 0.3,
    "dirichlet_max_retries": 20,
}

MLP_CONFIG = {
    "input_dim": len(SELECTED_FEATURES),
    "hidden_dims": (64, 32),
    "activation": "relu",
    "dropout": 0.1,
    "output_dim": 1,
}

CLIENT_CONFIG = {
    "num_clients": DATASET_CONFIG["num_clients"],
    "distribution": "iid",
    "local_epochs": 1,
    "batch_size": 32,
    "learning_rate": 0.001,
    "random_seed": DATASET_CONFIG["random_seed"],
}

SERVER_CONFIG = {
    "num_rounds": 5,
    "fit_fraction": 1.0,
    "evaluate_fraction": 1.0,
}

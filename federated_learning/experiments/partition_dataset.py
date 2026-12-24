import argparse
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from federated_learning.config import (
    DATASET_CONFIG,
    LABEL_COLUMN,
    LABEL_MAPPING,
    SELECTED_FEATURES,
    SELECTED_FEATURES_PATH,
)
from federated_learning.utils.data_loader import (
    load_processed_dataset,
    prepare_global_split,
    save_phase3_artifacts,
)
from federated_learning.utils.data_splitter import (
    dirichlet_noniid_partition,
    iid_partition,
)


def run_partitioning(
    dataset_path=None,
    output_dir="federated_learning/results",
    test_size=DATASET_CONFIG["test_size"],
    random_seed=DATASET_CONFIG["random_seed"],
    num_clients=DATASET_CONFIG["num_clients"],
    alpha=DATASET_CONFIG["dirichlet_alpha"],
    max_retries=DATASET_CONFIG["dirichlet_max_retries"],
):
    source_path = (
        Path(dataset_path)
        if dataset_path is not None
        else SELECTED_FEATURES_PATH
    )
    if not source_path.is_absolute():
        source_path = PROJECT_ROOT / source_path

    features, labels = load_processed_dataset(dataset_path)
    summary_frame = features.copy()
    summary_frame[LABEL_COLUMN] = labels.to_numpy()
    class_counts = {
        str(label): int((labels == label).sum())
        for label in (0, 1)
    }
    dataset_summary = {
        "source_csv": str(source_path.resolve()),
        "record_count": int(len(features)),
        "feature_columns": SELECTED_FEATURES,
        "target_column": LABEL_COLUMN,
        "label_mapping": LABEL_MAPPING,
        "class_counts": class_counts,
        "class_proportions": {
            label: count / len(labels)
            for label, count in class_counts.items()
        },
        "duplicate_full_rows": int(summary_frame.duplicated().sum()),
        "duplicate_rows_retained": True,
    }
    split = prepare_global_split(
        features,
        labels,
        test_size=test_size,
        random_seed=random_seed,
    )

    iid = iid_partition(
        split["y_train"],
        split["train_indices"],
        num_clients=num_clients,
        random_seed=random_seed,
    )
    non_iid = dirichlet_noniid_partition(
        split["y_train"],
        split["train_indices"],
        num_clients=num_clients,
        alpha=alpha,
        random_seed=random_seed,
        max_retries=max_retries,
    )

    return save_phase3_artifacts(
        split,
        iid,
        non_iid,
        output_dir=output_dir,
        alpha=alpha,
        num_clients=num_clients,
        dataset_summary=dataset_summary,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Create and save IID/non-IID VANET FL data partitions."
    )
    parser.add_argument("--dataset", default=None)
    parser.add_argument("--output-dir", default="federated_learning/results")
    parser.add_argument("--test-size", type=float, default=DATASET_CONFIG["test_size"])
    parser.add_argument("--seed", type=int, default=DATASET_CONFIG["random_seed"])
    parser.add_argument(
        "--num-clients",
        type=int,
        default=DATASET_CONFIG["num_clients"],
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=DATASET_CONFIG["dirichlet_alpha"],
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=DATASET_CONFIG["dirichlet_max_retries"],
    )
    args = parser.parse_args()

    result = run_partitioning(
        dataset_path=args.dataset,
        output_dir=args.output_dir,
        test_size=args.test_size,
        random_seed=args.seed,
        num_clients=args.num_clients,
        alpha=args.alpha,
        max_retries=args.max_retries,
    )
    print(json.dumps(result["partition_metadata"], indent=2))


if __name__ == "__main__":
    main()

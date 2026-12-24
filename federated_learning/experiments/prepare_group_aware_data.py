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
    save_phase3_artifacts,
)
from federated_learning.utils.data_splitter import (
    dirichlet_noniid_partition,
    iid_partition,
)
from federated_learning.utils.grouped_split import prepare_group_aware_split


def create_group_aware_artifacts(
    output_dir: str | Path,
    dataset_path: str | Path | None = None,
    random_seed: int = DATASET_CONFIG["random_seed"],
    num_clients: int = DATASET_CONFIG["num_clients"],
    alpha: float = DATASET_CONFIG["dirichlet_alpha"],
    n_splits: int = 5,
) -> dict:
    source_path = Path(dataset_path) if dataset_path is not None else SELECTED_FEATURES_PATH
    if not source_path.is_absolute():
        source_path = PROJECT_ROOT / source_path
    output_dir = Path(output_dir)
    if not output_dir.is_absolute():
        output_dir = PROJECT_ROOT / output_dir
    if output_dir.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing group-aware artifacts: {output_dir}"
        )

    features, labels = load_processed_dataset(source_path)
    split = prepare_group_aware_split(
        features,
        labels,
        random_seed=random_seed,
        n_splits=n_splits,
    )
    iid = iid_partition(
        split["y_train"],
        split["train_indices"],
        num_clients=num_clients,
        random_seed=random_seed,
    )
    noniid = dirichlet_noniid_partition(
        split["y_train"],
        split["train_indices"],
        num_clients=num_clients,
        alpha=alpha,
        random_seed=random_seed,
        max_retries=DATASET_CONFIG["dirichlet_max_retries"],
    )

    labeled_features = features.copy()
    labeled_features[LABEL_COLUMN] = labels.to_numpy()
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
        "duplicate_full_rows": int(labeled_features.duplicated().sum()),
        "duplicate_rows_retained": True,
        "split_type": "group_aware",
    }
    saved = save_phase3_artifacts(
        split,
        iid,
        noniid,
        output_dir=output_dir,
        alpha=alpha,
        num_clients=num_clients,
        dataset_summary=dataset_summary,
    )
    group_metadata = {
        "split_strategy": "StratifiedGroupKFold",
        "n_splits": n_splits,
        "random_seed": random_seed,
        "unique_content_groups": split["unique_group_count"],
        "train_content_groups": split["train_group_count"],
        "test_content_groups": split["test_group_count"],
        "group_overlap": int(
            len(
                set(split["train_group_ids"].tolist())
                & set(split["test_group_ids"].tolist())
            )
        ),
        "train_samples": int(len(split["train_indices"])),
        "test_samples": int(len(split["test_indices"])),
        "actual_test_fraction": split["test_size"],
        "train_label_counts": {
            str(label): int((split["y_train"] == label).sum())
            for label in (0, 1)
        },
        "test_label_counts": {
            str(label): int((split["y_test"] == label).sum())
            for label in (0, 1)
        },
        "scaler_fitted_on": "group_aware_training_data_only",
        "duplicate_rows_removed": 0,
    }
    (output_dir / "group_split_metadata.json").write_text(
        json.dumps(group_metadata, indent=2),
        encoding="utf-8",
    )
    return {
        **saved,
        "group_split_metadata": group_metadata,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Build separate group-aware Phase 3 artifacts."
    )
    parser.add_argument("--dataset", default=None)
    parser.add_argument("--output-dir", required=True)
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
    parser.add_argument("--splits", type=int, default=5)
    args = parser.parse_args(argv)
    result = create_group_aware_artifacts(
        output_dir=args.output_dir,
        dataset_path=args.dataset,
        random_seed=args.seed,
        num_clients=args.num_clients,
        alpha=args.alpha,
        n_splits=args.splits,
    )
    print(json.dumps(result["group_split_metadata"], indent=2))


if __name__ == "__main__":
    main()

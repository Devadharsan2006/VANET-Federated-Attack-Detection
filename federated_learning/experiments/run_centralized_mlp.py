import argparse
import csv
import json
import sys
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from federated_learning.config import MLP_CONFIG, SELECTED_FEATURES
from federated_learning.models.mlp import MLPConfig, VANETMLP
from federated_learning.utils.data_loader import load_processed_dataset
from federated_learning.utils.dataset_audit import audit_duplicate_data
from federated_learning.utils.evaluation import binary_classification_report
from federated_learning.clients.local_training import evaluate_local_model


def _load_global_arrays(
    artifact_dir: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    schema = json.loads((artifact_dir / "feature_schema.json").read_text(encoding="utf-8"))
    if schema.get("feature_columns") != SELECTED_FEATURES:
        raise ValueError("Saved feature order does not match the MLP input schema")
    scaler = joblib.load(artifact_dir / "global_scaler.joblib")
    if getattr(scaler, "n_features_in_", None) != len(SELECTED_FEATURES):
        raise ValueError("Saved scaler input dimension does not match the feature schema")

    with np.load(artifact_dir / "global_split.npz", allow_pickle=False) as split:
        arrays = {key: split[key] for key in split.files}
    X_train = arrays["X_train"]
    y_train = arrays["y_train"]
    X_test = arrays["X_test"]
    y_test = arrays["y_test"]
    train_indices = arrays["train_indices"].astype(np.int64, copy=False)
    test_indices = arrays["test_indices"].astype(np.int64, copy=False)
    if X_train.shape != (len(train_indices), len(SELECTED_FEATURES)):
        raise ValueError("Saved training data does not match the global split/schema")
    if X_test.shape != (len(test_indices), len(SELECTED_FEATURES)):
        raise ValueError("Saved test data does not match the global split/schema")
    if len(y_train) != len(train_indices) or len(y_test) != len(test_indices):
        raise ValueError("Saved split labels do not align with the data indices")
    if not np.isfinite(X_train).all() or not np.isfinite(X_test).all():
        raise ValueError("Saved scaled features contain non-finite values")
    if not np.isin(y_train, [0, 1]).all() or not np.isin(y_test, [0, 1]).all():
        raise ValueError("Saved split labels must be binary")

    summary = json.loads(
        (artifact_dir / "dataset_summary.json").read_text(encoding="utf-8")
    )
    source_features, source_labels = load_processed_dataset(summary["source_csv"])
    if len(source_features) != len(train_indices) + len(test_indices):
        raise ValueError("Global split does not match the configured source dataset")
    if set(train_indices) & set(test_indices):
        raise ValueError("Global train and test indices overlap")
    np.testing.assert_array_equal(
        y_train,
        source_labels.iloc[train_indices].to_numpy(dtype=np.int64),
    )
    np.testing.assert_array_equal(
        y_test,
        source_labels.iloc[test_indices].to_numpy(dtype=np.int64),
    )
    raw_train = source_features.iloc[train_indices].to_numpy(dtype=np.float64)
    raw_test = source_features.iloc[test_indices].to_numpy(dtype=np.float64)
    np.testing.assert_allclose(scaler.mean_, raw_train.mean(axis=0), rtol=0, atol=1e-10)
    np.testing.assert_allclose(
        X_train,
        scaler.transform(raw_train),
        rtol=0,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        X_test,
        scaler.transform(raw_test),
        rtol=0,
        atol=1e-12,
    )
    return X_train, y_train, X_test, y_test, summary


def run_centralized_mlp(
    artifact_dir: str | Path,
    output_dir: str | Path,
    epochs: int = 5,
    batch_size: int = 32,
    learning_rate: float = 0.001,
    random_seed: int = 42,
    model_config: MLPConfig | None = None,
) -> dict[str, Any]:
    if epochs <= 0 or batch_size <= 0 or learning_rate <= 0:
        raise ValueError("epochs, batch_size and learning_rate must be positive")

    artifact_dir = Path(artifact_dir)
    if not artifact_dir.is_absolute():
        artifact_dir = PROJECT_ROOT / artifact_dir
    output_dir = Path(output_dir)
    if not output_dir.is_absolute():
        output_dir = PROJECT_ROOT / output_dir
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite centralized MLP output: {output_dir}")

    X_train, y_train, X_test, y_test, dataset_summary = _load_global_arrays(
        artifact_dir
    )
    resolved_model_config = model_config or MLPConfig(**MLP_CONFIG)
    if resolved_model_config.input_dim != len(SELECTED_FEATURES):
        raise ValueError("Centralized MLP input dimension does not match the schema")

    torch.manual_seed(random_seed)
    torch.set_num_threads(1)
    model = VANETMLP(resolved_model_config)
    initial_state = {
        name: tensor.detach().cpu().clone()
        for name, tensor in model.state_dict().items()
    }
    x_tensor = torch.as_tensor(X_train, dtype=torch.float32)
    y_tensor = torch.as_tensor(y_train, dtype=torch.float32)
    generator = torch.Generator()
    generator.manual_seed(random_seed)
    loader = DataLoader(
        TensorDataset(x_tensor, y_tensor),
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.BCEWithLogitsLoss()
    training_history = []
    experiment_started_at = datetime.now().astimezone()
    experiment_started_perf = time.perf_counter()

    for epoch in range(1, epochs + 1):
        epoch_started = time.perf_counter()
        model.train()
        weighted_loss = 0.0
        examples_seen = 0
        for batch_features, batch_labels in loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch_features)
            loss = criterion(logits, batch_labels)
            if not torch.isfinite(loss):
                raise FloatingPointError("Centralized MLP produced a non-finite loss")
            loss.backward()
            optimizer.step()
            batch_size_actual = len(batch_labels)
            weighted_loss += float(loss.item()) * batch_size_actual
            examples_seen += batch_size_actual

        train_metrics = evaluate_local_model(model, X_train, y_train)
        training_history.append(
            {
                "epoch": epoch,
                "optimization_loss": weighted_loss / examples_seen,
                "train_loss": train_metrics["loss"],
                "train_accuracy": train_metrics["accuracy"],
                "duration_seconds": time.perf_counter() - epoch_started,
            }
        )

    experiment_duration = time.perf_counter() - experiment_started_perf
    test_metrics = evaluate_local_model(model, X_test, y_test)
    with torch.no_grad():
        predictions = (
            (model(torch.as_tensor(X_test, dtype=torch.float32)) >= 0)
            .to(torch.int64)
            .cpu()
            .numpy()
        )
    report = binary_classification_report(y_test, predictions)
    final_state = model.state_dict()
    parameters_changed = any(
        not torch.equal(initial_state[name], final_state[name].detach().cpu())
        for name in initial_state
    )
    if not parameters_changed:
        raise RuntimeError("Centralized MLP parameters did not change during training")

    output_dir.mkdir(parents=True, exist_ok=False)
    torch.save(
        {
            "state_dict": {
                name: tensor.detach().cpu()
                for name, tensor in model.state_dict().items()
            },
            "model_config": asdict(resolved_model_config),
            "feature_columns": SELECTED_FEATURES,
            "experiment": "centralized_mlp",
        },
        output_dir / "global_model.pt",
    )
    training_config = {
        "experiment": "centralized_mlp",
        "artifact_dir": str(artifact_dir.resolve()),
        "dataset_summary": dataset_summary,
        "training_samples": len(y_train),
        "test_samples": len(y_test),
        "uses_complete_global_training_set": True,
        "epochs": epochs,
        "equivalent_federated_rounds": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "optimizer": "Adam",
        "loss": "BCEWithLogitsLoss",
        "random_seed": random_seed,
        "model": asdict(resolved_model_config),
        "feature_columns": SELECTED_FEATURES,
    }
    (output_dir / "training_config.json").write_text(
        json.dumps(training_config, indent=2),
        encoding="utf-8",
    )
    (output_dir / "model_config.json").write_text(
        json.dumps(asdict(resolved_model_config), indent=2),
        encoding="utf-8",
    )
    (output_dir / "training_history.json").write_text(
        json.dumps(training_history, indent=2),
        encoding="utf-8",
    )
    with (output_dir / "training_history.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=[
                "epoch",
                "optimization_loss",
                "train_loss",
                "train_accuracy",
                "duration_seconds",
            ],
        )
        writer.writeheader()
        writer.writerows(training_history)

    (output_dir / "metrics.json").write_text(
        json.dumps(
            {
                "positive_class": "Attack",
                "test_samples": len(y_test),
                "global_test_metrics": test_metrics,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    metric_fields = [
        "test_samples",
        "loss",
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "fpr",
        "fnr",
        "tn",
        "fp",
        "fn",
        "tp",
        "confusion_matrix",
    ]
    with (output_dir / "metrics.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=metric_fields)
        writer.writeheader()
        writer.writerow(
            {
                "test_samples": len(y_test),
                "loss": test_metrics["loss"],
                **{
                    key: json.dumps(test_metrics[key])
                    if key == "confusion_matrix"
                    else test_metrics[key]
                    for key in metric_fields
                    if key not in {"test_samples", "loss"}
                },
            }
        )
    (output_dir / "classification_report.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )
    (output_dir / "confusion_matrix.json").write_text(
        json.dumps(
            {
                "labels": ["Normal", "Attack"],
                "matrix": test_metrics["confusion_matrix"],
                **{
                    key: test_metrics[key]
                    for key in ("tn", "fp", "fn", "tp")
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    audit = audit_duplicate_data(dataset_summary["source_csv"], artifact_dir)
    (output_dir / "experiment_metadata.json").write_text(
        json.dumps(
            {
                "started_at": experiment_started_at.isoformat(),
                "completed_at": datetime.now().astimezone().isoformat(),
                "experiment_duration_seconds": experiment_duration,
                "model_parameters_changed": parameters_changed,
                "global_duplicate_audit": audit,
                "evaluation_split": (
                    "group_aware"
                    if dataset_summary.get("split_type") == "group_aware"
                    else "original_phase3_split"
                ),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (output_dir / "timing_measurements.json").write_text(
        json.dumps(
            {
                "training_duration_seconds": experiment_duration,
                "per_epoch": training_history,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return {
        "output_dir": str(output_dir),
        "epochs": epochs,
        "metrics": test_metrics,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Train and evaluate the centralized VANET MLP baseline."
    )
    parser.add_argument("--artifact-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    result = run_centralized_mlp(
        artifact_dir=args.artifact_dir,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        random_seed=args.seed,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


METRIC_FIELDS = ("accuracy", "precision", "recall", "f1_score", "fpr", "fnr")
METRIC_LABELS = {
    "accuracy": "Accuracy",
    "precision": "Precision (Attack)",
    "recall": "Recall (Attack)",
    "f1_score": "F1-score (Attack)",
    "fpr": "False Positive Rate",
    "fnr": "False Negative Rate",
}


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _model_result(
    name: str,
    result_dir: Path,
    metric_key: str,
    split_label: str,
) -> dict[str, Any]:
    metrics_data = _read_json(result_dir / "metrics.json")
    metrics = metrics_data[metric_key]
    training_config = _read_json(result_dir / "training_config.json")
    return {
        "approach": name,
        "status": "evaluated",
        "evaluation_split": split_label,
        "test_samples": int(metrics_data.get("test_samples", training_config["test_samples"])),
        **{key: metrics[key] for key in METRIC_FIELDS},
        "loss": metrics["loss"],
        "tn": metrics["tn"],
        "fp": metrics["fp"],
        "fn": metrics["fn"],
        "tp": metrics["tp"],
        "confusion_matrix": metrics["confusion_matrix"],
        "result_dir": str(result_dir.resolve()),
        "classification_report": str(
            (result_dir / "classification_report.json").resolve()
        ),
        "round_history": (
            str((result_dir / "round_history.json").resolve())
            if (result_dir / "round_history.json").is_file()
            else None
        ),
    }


def _missing_model_result(name: str) -> dict[str, Any]:
    return {
        "approach": name,
        "status": "not_evaluated",
        "evaluation_split": "not available",
        "test_samples": None,
        "reason": (
            "No saved original model artifact was present; retraining was not "
            "performed because approval was not granted."
        ),
    }


def _plot_metric_comparison(
    original_results: list[dict[str, Any]],
    graph_dir: Path,
) -> list[Path]:
    paths = []
    for metric in METRIC_FIELDS:
        fig, axis = plt.subplots(figsize=(8, 4.8))
        names = [result["approach"] for result in original_results]
        values = [result[metric] for result in original_results]
        axis.bar(names, values, color=["#4C78A8", "#F58518", "#54A24B"])
        axis.set(
            title=f"Original Split: {METRIC_LABELS[metric]} Comparison",
            ylabel=METRIC_LABELS[metric],
        )
        axis.set_ylim(0, 1)
        axis.tick_params(axis="x", labelrotation=15)
        axis.grid(axis="y", alpha=0.3)
        axis.text(
            0.99,
            0.98,
            "RF/XGBoost omitted: no saved artifacts",
            ha="right",
            va="top",
            transform=axis.transAxes,
            fontsize=8,
        )
        fig.tight_layout()
        path = graph_dir / f"original_{metric}_comparison.png"
        fig.savefig(path, dpi=160)
        plt.close(fig)
        paths.append(path)
    return paths


def _plot_confusion_matrices(
    evaluated_results: list[dict[str, Any]],
    graph_dir: Path,
) -> Path:
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    max_count = max(
        int(np.max(result["confusion_matrix"])) for result in evaluated_results
    )
    colorbar_axis = fig.add_axes([0.92, 0.18, 0.018, 0.64])
    for axis, result in zip(axes.flat, evaluated_results, strict=True):
        matrix = np.asarray(result["confusion_matrix"], dtype=np.int64)
        image = axis.imshow(matrix, cmap="Blues", vmin=0, vmax=max_count)
        for row in range(2):
            for column in range(2):
                axis.text(
                    column,
                    row,
                    f"{matrix[row, column]:,}",
                    ha="center",
                    va="center",
                    color="black",
                )
        axis.set(
            title=result["approach"],
            xticks=[0, 1],
            yticks=[0, 1],
            xticklabels=["Normal", "Attack"],
            yticklabels=["Normal", "Attack"],
            xlabel="Predicted",
            ylabel="Actual",
        )
    fig.colorbar(image, cax=colorbar_axis, label="Records")
    fig.suptitle("Confusion Matrices (Attack is Positive Class)", y=0.97)
    fig.subplots_adjust(
        left=0.06,
        right=0.89,
        top=0.88,
        bottom=0.1,
        wspace=0.4,
        hspace=0.48,
    )
    path = graph_dir / "confusion_matrices.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def _plot_convergence(
    run_dirs: dict[str, Path],
    graph_dir: Path,
) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for label, run_dir in run_dirs.items():
        history = _read_json(run_dir / "round_history.json")
        rounds = [record["round"] for record in history]
        axes[0].plot(
            rounds,
            [record["global_evaluation_accuracy"] for record in history],
            marker="o",
            label=label,
        )
        axes[1].plot(
            rounds,
            [record["global_evaluation_loss"] for record in history],
            marker="o",
            label=label,
        )
    axes[0].set(title="Global Test Accuracy", xlabel="Round", ylabel="Accuracy")
    axes[0].set_ylim(0, 1)
    axes[1].set(title="Global Test Loss", xlabel="Round", ylabel="BCE loss")
    for axis in axes:
        axis.grid(True, alpha=0.3)
        axis.legend(fontsize=8)
    fig.suptitle("IID vs Non-IID Convergence (Separate Evaluation Splits)")
    fig.tight_layout()
    path = graph_dir / "iid_noniid_convergence.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def _plot_grouped_split_comparison(
    original: list[dict[str, Any]],
    grouped: list[dict[str, Any]],
    graph_dir: Path,
) -> Path:
    metrics = ("accuracy", "precision", "recall", "f1_score")
    method_pairs = list(zip(original, grouped, strict=True))
    fig, axes = plt.subplots(1, len(metrics), figsize=(15, 4.8))
    x = np.arange(len(method_pairs))
    width = 0.36
    for axis, metric in zip(axes, metrics, strict=True):
        axis.bar(
            x - width / 2,
            [pair[0][metric] for pair in method_pairs],
            width,
            label="Original row split",
        )
        axis.bar(
            x + width / 2,
            [pair[1][metric] for pair in method_pairs],
            width,
            label="Group-aware split",
        )
        axis.set(
            title=METRIC_LABELS[metric],
            xticks=x,
            xticklabels=["Central MLP", "FL IID", "FL Non-IID"],
        )
        axis.set_ylim(0, 1)
        axis.tick_params(axis="x", labelrotation=20)
        axis.grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=7)
    fig.suptitle(
        "Original vs Group-Aware Evaluation\n"
        "(Different held-out sets; descriptive comparison, not paired)"
    )
    fig.tight_layout()
    path = graph_dir / "original_vs_group_aware_metrics.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def create_phase7_comparison(
    original_centralized_dir: str | Path,
    original_iid_dir: str | Path,
    original_noniid_dir: str | Path,
    group_artifact_dir: str | Path,
    group_centralized_dir: str | Path,
    group_iid_dir: str | Path,
    group_noniid_dir: str | Path,
    output_dir: str | Path,
) -> dict[str, Any]:
    original_centralized_dir = Path(original_centralized_dir)
    original_iid_dir = Path(original_iid_dir)
    original_noniid_dir = Path(original_noniid_dir)
    group_artifact_dir = Path(group_artifact_dir)
    group_centralized_dir = Path(group_centralized_dir)
    group_iid_dir = Path(group_iid_dir)
    group_noniid_dir = Path(group_noniid_dir)
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite Phase 7 comparison: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=False)
    graph_dir = output_dir / "graphs"
    graph_dir.mkdir()

    original = [
        _missing_model_result("Original Random Forest"),
        _missing_model_result("Original XGBoost"),
        _model_result(
            "Centralized MLP",
            original_centralized_dir,
            "global_test_metrics",
            "Original Phase 3 stratified split",
        ),
        _model_result(
            "Federated MLP (IID)",
            original_iid_dir,
            "final_global_test_metrics",
            "Original Phase 3 stratified split",
        ),
        _model_result(
            "Federated MLP (Non-IID)",
            original_noniid_dir,
            "final_global_test_metrics",
            "Original Phase 3 stratified split",
        ),
    ]
    grouped = [
        _model_result(
            "Group-aware Centralized MLP",
            group_centralized_dir,
            "global_test_metrics",
            "StratifiedGroupKFold, 5 folds",
        ),
        _model_result(
            "Group-aware Federated MLP (IID)",
            group_iid_dir,
            "final_global_test_metrics",
            "StratifiedGroupKFold, 5 folds",
        ),
        _model_result(
            "Group-aware Federated MLP (Non-IID)",
            group_noniid_dir,
            "final_global_test_metrics",
            "StratifiedGroupKFold, 5 folds",
        ),
    ]
    available_original = original[2:]
    all_evaluated = available_original + grouped
    group_split_metadata = _read_json(
        group_artifact_dir / "group_split_metadata.json"
    )
    original_audit = _read_json(
        original_iid_dir / "experiment_metadata.json"
    )["duplicate_data_audit"]
    group_audit = _read_json(
        group_iid_dir / "experiment_metadata.json"
    )["duplicate_data_audit"]

    metric_rows = original + grouped
    fields = [
        "approach",
        "status",
        "evaluation_split",
        "test_samples",
        *METRIC_FIELDS,
        "loss",
        "tn",
        "fp",
        "fn",
        "tp",
        "confusion_matrix",
        "result_dir",
        "classification_report",
        "reason",
    ]
    with (output_dir / "comparative_metrics.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for result in metric_rows:
            row = dict(result)
            if "confusion_matrix" in row:
                row["confusion_matrix"] = json.dumps(row["confusion_matrix"])
            writer.writerow(row)
    (output_dir / "comparative_metrics.json").write_text(
        json.dumps(
            {
                "positive_class": "Attack",
                "original_split_approaches": original,
                "group_aware_approaches": grouped,
                "random_forest_xgboost_status": "not evaluated; saved artifacts absent",
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    graphs = _plot_metric_comparison(available_original, graph_dir)
    graphs.append(_plot_confusion_matrices(all_evaluated, graph_dir))
    graphs.append(
        _plot_convergence(
            {
                "Original IID": original_iid_dir,
                "Original Non-IID": original_noniid_dir,
                "Group-aware IID": group_iid_dir,
                "Group-aware Non-IID": group_noniid_dir,
            },
            graph_dir,
        )
    )
    graphs.append(
        _plot_grouped_split_comparison(available_original, grouped, graph_dir)
    )

    original_fl = original[3:]
    group_fl = grouped[1:]
    analysis = {
        "interpretation_caveat": (
            "Original and group-aware test sets differ. Their metric differences "
            "are descriptive, not paired estimates."
        ),
        "original_test_duplicate_audit": original_audit["train_test"],
        "group_aware_test_duplicate_audit": group_audit["train_test"],
        "group_split": group_split_metadata,
        "centralized_minus_iid_accuracy": (
            original[2]["accuracy"] - original[3]["accuracy"]
        ),
        "iid_minus_noniid_accuracy": (
            original[3]["accuracy"] - original[4]["accuracy"]
        ),
        "iid_minus_noniid_attack_recall": (
            original[3]["recall"] - original[4]["recall"]
        ),
        "original_vs_group_aware": {
            original_result["approach"]: {
                "accuracy_delta": (
                    grouped_result["accuracy"] - original_result["accuracy"]
                ),
                "attack_recall_delta": (
                    grouped_result["recall"] - original_result["recall"]
                ),
                "f1_delta": grouped_result["f1_score"] - original_result["f1_score"],
                "original_test_samples": original_result["test_samples"],
                "group_aware_test_samples": grouped_result["test_samples"],
            }
            for original_result, grouped_result in zip(
                [original[2], original[3], original[4]],
                grouped,
                strict=True,
            )
        },
        "notes": [
            "Attack is the positive class.",
            "The original random row split has exact duplicate feature-label contents across train and test.",
            "The group-aware split kept all exact feature-label groups on one side and retained all records.",
            "No Random Forest or XGBoost model artifact was available; neither was retrained.",
            "False negatives are missed attacks and have direct VANET security implications.",
        ],
        "graphs": [str(path.resolve()) for path in graphs],
    }
    (output_dir / "research_analysis.json").write_text(
        json.dumps(analysis, indent=2),
        encoding="utf-8",
    )
    (output_dir / "graph_manifest.json").write_text(
        json.dumps(
            {
                "graphs": [str(path.resolve()) for path in graphs],
                "metrics_plotted": list(METRIC_FIELDS),
                "confusion_matrices": [item["approach"] for item in all_evaluated],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return {
        "output_dir": str(output_dir.resolve()),
        "graphs": [str(path.resolve()) for path in graphs],
        "original_results": original,
        "group_aware_results": grouped,
        "analysis": analysis,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Compare original and group-aware Phase 7 model evaluations."
    )
    for argument in (
        "original-centralized-dir",
        "original-iid-dir",
        "original-noniid-dir",
        "group-artifact-dir",
        "group-centralized-dir",
        "group-iid-dir",
        "group-noniid-dir",
        "output-dir",
    ):
        parser.add_argument(f"--{argument}", required=True)
    args = parser.parse_args(argv)
    result = create_phase7_comparison(
        original_centralized_dir=args.original_centralized_dir,
        original_iid_dir=args.original_iid_dir,
        original_noniid_dir=args.original_noniid_dir,
        group_artifact_dir=args.group_artifact_dir,
        group_centralized_dir=args.group_centralized_dir,
        group_iid_dir=args.group_iid_dir,
        group_noniid_dir=args.group_noniid_dir,
        output_dir=args.output_dir,
    )
    print(json.dumps({key: value for key, value in result.items() if key != "analysis"}, indent=2))


if __name__ == "__main__":
    main()

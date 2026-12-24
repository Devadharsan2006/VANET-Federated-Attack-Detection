import argparse
import json
import shutil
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


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _rounds(run_dir: Path) -> list[dict[str, Any]]:
    history = _read_json(run_dir / "round_history.json")
    if not history:
        raise ValueError(f"No round history found in {run_dir}")
    return history


def _save_accuracy_plot(
    history: list[dict[str, Any]],
    label: str,
    output_path: Path,
) -> None:
    rounds = [record["round"] for record in history]
    accuracy = [record["global_evaluation_accuracy"] for record in history]
    fig, axis = plt.subplots(figsize=(7, 4.5))
    axis.plot(rounds, accuracy, marker="o", label=label)
    axis.set(title=f"{label} Global Test Accuracy", xlabel="Communication round")
    axis.set_ylabel("Accuracy")
    axis.set_ylim(0, 1)
    axis.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def generate_phase6_graphs(
    iid_dir: str | Path,
    noniid_dir: str | Path,
    comparison_dir: str | Path,
) -> list[Path]:
    iid_dir = Path(iid_dir)
    noniid_dir = Path(noniid_dir)
    comparison_dir = Path(comparison_dir)
    comparison_dir.mkdir(parents=True, exist_ok=False)

    histories = {
        "IID": _rounds(iid_dir),
        "Non-IID": _rounds(noniid_dir),
    }
    run_dirs = {"IID": iid_dir, "Non-IID": noniid_dir}
    graphs: list[Path] = []

    for label, history in histories.items():
        path = comparison_dir / f"{label.lower().replace('-', '')}_accuracy_vs_rounds.png"
        _save_accuracy_plot(history, label, path)
        graphs.append(path)

    fig, axis = plt.subplots(figsize=(7, 4.5))
    for label, history in histories.items():
        axis.plot(
            [record["round"] for record in history],
            [record["global_evaluation_accuracy"] for record in history],
            marker="o",
            label=label,
        )
    axis.set(title="Global Test Accuracy Comparison", xlabel="Communication round")
    axis.set_ylabel("Accuracy")
    axis.set_ylim(0, 1)
    axis.grid(True, alpha=0.3)
    axis.legend()
    fig.tight_layout()
    path = comparison_dir / "iid_noniid_accuracy_comparison.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    graphs.append(path)

    fig, axis = plt.subplots(figsize=(7, 4.5))
    for label, history in histories.items():
        axis.plot(
            [record["round"] for record in history],
            [record["global_evaluation_loss"] for record in history],
            marker="o",
            label=label,
        )
    axis.set(title="Global Test Loss Comparison", xlabel="Communication round")
    axis.set_ylabel("Binary cross-entropy loss")
    axis.grid(True, alpha=0.3)
    axis.legend()
    fig.tight_layout()
    path = comparison_dir / "iid_noniid_loss_comparison.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    graphs.append(path)

    client_distributions = {
        label: _read_json(run_dir / "client_distribution.json")
        for label, run_dir in run_dirs.items()
    }
    client_ids = sorted(
        client_distributions["IID"],
        key=lambda client_id: int(client_id),
    )
    x = np.arange(len(client_ids))
    width = 0.36
    fig, axis = plt.subplots(figsize=(8, 4.5))
    for offset, label in ((-width / 2, "IID"), (width / 2, "Non-IID")):
        samples = [
            client_distributions[label][client_id]["sample_count"]
            for client_id in client_ids
        ]
        axis.bar(x + offset, samples, width, label=label)
    axis.set(
        title="Client Training Sample Counts",
        xlabel="Client",
        ylabel="Training samples",
        xticks=x,
        xticklabels=client_ids,
    )
    axis.legend()
    axis.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    path = comparison_dir / "client_sample_distribution.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    graphs.append(path)

    fig, axis = plt.subplots(figsize=(10, 5))
    labels = [f"{mode} C{client_id}" for mode in ("IID", "Non-IID") for client_id in client_ids]
    normal = [
        client_distributions[mode][client_id]["label_counts"]["0"]
        for mode in ("IID", "Non-IID")
        for client_id in client_ids
    ]
    attack = [
        client_distributions[mode][client_id]["label_counts"]["1"]
        for mode in ("IID", "Non-IID")
        for client_id in client_ids
    ]
    x = np.arange(len(labels))
    axis.bar(x, normal, label="Normal")
    axis.bar(x, attack, bottom=normal, label="Attack")
    axis.set(
        title="Client-wise Normal/Attack Training Distribution",
        xlabel="Distribution and client",
        ylabel="Training samples",
        xticks=x,
        xticklabels=labels,
    )
    axis.tick_params(axis="x", labelrotation=35)
    axis.legend()
    axis.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    path = comparison_dir / "client_attack_normal_distribution.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    graphs.append(path)

    timing = {
        label: _read_json(run_dir / "timing_measurements.json")
        for label, run_dir in run_dirs.items()
    }
    timing_categories = (
        ("Local training sum", "local_training_duration_sum_seconds"),
        ("Aggregation sum", "aggregation_duration_sum_seconds"),
        ("Round wall-time sum", "round_wall_duration_sum_seconds"),
    )
    x = np.arange(len(timing_categories))
    width = 0.36
    fig, axis = plt.subplots(figsize=(8, 4.5))
    for offset, label in ((-width / 2, "IID"), (width / 2, "Non-IID")):
        values = [timing[label][key] for _, key in timing_categories]
        axis.bar(x + offset, values, width, label=label)
    axis.set(
        title="Measured Training and Server Timing",
        xlabel="Timing measure",
        ylabel="Seconds",
        xticks=x,
        xticklabels=[name for name, _ in timing_categories],
    )
    axis.tick_params(axis="x", labelrotation=15)
    axis.legend()
    axis.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    path = comparison_dir / "training_time_comparison.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    graphs.append(path)

    communication = {
        label: _read_json(run_dir / "communication_measurements.json")
        for label, run_dir in run_dirs.items()
    }
    communication_categories = (
        ("Upload", "estimated_upload_volume_bytes"),
        ("Download", "estimated_download_volume_bytes"),
        ("Total", "estimated_total_communication_volume_bytes"),
    )
    x = np.arange(len(communication_categories))
    fig, axis = plt.subplots(figsize=(8, 4.5))
    for offset, label in ((-width / 2, "IID"), (width / 2, "Non-IID")):
        values = [
            communication[label]["totals"][key] / (1024 * 1024)
            for _, key in communication_categories
        ]
        axis.bar(x + offset, values, width, label=label)
    axis.set(
        title="Estimated Raw Model-Parameter Payload",
        xlabel="Payload direction",
        ylabel="MiB across completed rounds",
        xticks=x,
        xticklabels=[name for name, _ in communication_categories],
    )
    axis.legend()
    axis.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    path = comparison_dir / "communication_overhead_comparison.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    graphs.append(path)

    for run_dir in run_dirs.values():
        graph_dir = run_dir / "graphs"
        graph_dir.mkdir(exist_ok=False)
        for graph in graphs:
            shutil.copy2(graph, graph_dir / graph.name)

    comparison = {
        "iid_result_dir": str(iid_dir.resolve()),
        "noniid_result_dir": str(noniid_dir.resolve()),
        "graphs": [str(path.resolve()) for path in graphs],
    }
    (comparison_dir / "comparison_metadata.json").write_text(
        json.dumps(comparison, indent=2),
        encoding="utf-8",
    )
    return graphs


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Generate Phase 6 graphs from completed real IID and Non-IID runs."
    )
    parser.add_argument("--iid-dir", required=True)
    parser.add_argument("--noniid-dir", required=True)
    parser.add_argument("--comparison-dir", required=True)
    args = parser.parse_args(argv)
    paths = generate_phase6_graphs(
        args.iid_dir,
        args.noniid_dir,
        args.comparison_dir,
    )
    print(json.dumps({"graphs": [str(path) for path in paths]}, indent=2))


if __name__ == "__main__":
    main()

import numpy as np

from federated_learning.config import DATASET_CONFIG


class PartitionError(RuntimeError):
    pass


def validate_partition(
    train_indices: np.ndarray,
    partitions: dict[int, np.ndarray],
    num_clients: int,
) -> None:
    expected = set(np.asarray(train_indices, dtype=np.int64).tolist())
    all_indices = []
    for client_id in range(num_clients):
        if client_id not in partitions:
            raise PartitionError(f"Missing partition for client {client_id}")
        client_indices = np.asarray(partitions[client_id], dtype=np.int64)
        if len(client_indices) == 0:
            raise PartitionError(f"Client {client_id} received zero records")
        all_indices.extend(client_indices.tolist())

    if len(all_indices) != len(set(all_indices)):
        raise PartitionError("Client partitions overlap")
    if set(all_indices) != expected:
        raise PartitionError("Client partitions do not cover the complete training set")


def iid_partition(
    y_train: np.ndarray,
    train_indices: np.ndarray,
    num_clients: int = DATASET_CONFIG["num_clients"],
    random_seed: int = DATASET_CONFIG["random_seed"],
) -> dict[int, np.ndarray]:
    rng = np.random.default_rng(random_seed)
    partitions = {client_id: [] for client_id in range(num_clients)}

    for label in sorted(np.unique(y_train)):
        label_indices = np.asarray(train_indices)[np.asarray(y_train) == label]
        label_indices = rng.permutation(label_indices)
        splits = np.array_split(label_indices, num_clients)
        for client_id, split in enumerate(splits):
            partitions[client_id].extend(split.tolist())

    result = {
        client_id: np.asarray(partitions[client_id], dtype=np.int64)
        for client_id in range(num_clients)
    }
    validate_partition(train_indices, result, num_clients)
    return result


def _allocate_dirichlet_label(
    label_indices: np.ndarray,
    num_clients: int,
    proportions: np.ndarray,
    rng: np.random.Generator,
) -> dict[int, list[int]]:
    exact_counts = len(label_indices) * proportions
    floor_counts = np.floor(exact_counts).astype(np.int64)
    remaining = len(label_indices) - int(floor_counts.sum())
    remainder_order = np.argsort(-(exact_counts - floor_counts), kind="stable")

    allocated = floor_counts.copy()
    for client_id in remainder_order[:remaining]:
        allocated[client_id] += 1

    shuffled = rng.permutation(label_indices)
    offset = 0
    result = {client_id: [] for client_id in range(num_clients)}
    for client_id, count in enumerate(allocated):
        result[client_id].extend(shuffled[offset:offset + count].tolist())
        offset += count
    return result


def dirichlet_noniid_partition(
    y_train: np.ndarray,
    train_indices: np.ndarray,
    num_clients: int = DATASET_CONFIG["num_clients"],
    alpha: float = DATASET_CONFIG["dirichlet_alpha"],
    random_seed: int = DATASET_CONFIG["random_seed"],
    max_retries: int = DATASET_CONFIG["dirichlet_max_retries"],
) -> dict[int, np.ndarray]:
    if alpha <= 0:
        raise ValueError("Dirichlet alpha must be greater than zero")

    labels = sorted(np.unique(y_train))
    for attempt in range(max_retries):
        attempt_seed = random_seed + attempt
        rng = np.random.default_rng(attempt_seed)
        partitions = {client_id: [] for client_id in range(num_clients)}

        for label in labels:
            label_indices = np.asarray(train_indices)[np.asarray(y_train) == label]
            proportions = rng.dirichlet(np.full(num_clients, alpha))
            allocation = _allocate_dirichlet_label(
                label_indices,
                num_clients,
                proportions,
                rng,
            )
            for client_id in range(num_clients):
                partitions[client_id].extend(allocation[client_id])

        result = {
            client_id: np.asarray(
                np.unique(partitions[client_id]),
                dtype=np.int64,
            )
            for client_id in range(num_clients)
        }
        try:
            validate_partition(train_indices, result, num_clients)
            return result
        except PartitionError:
            continue

    raise PartitionError(
        "Dirichlet partition generation failed after "
        f"{max_retries} deterministic retries; no non-IID partition was saved."
    )

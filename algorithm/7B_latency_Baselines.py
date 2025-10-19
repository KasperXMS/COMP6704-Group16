from typing import List, Tuple

import numpy as np

try:
    # module mode
    from .latency_input import (
        num_layers,
        num_nodes,
        node_compute_times,
        node_memories,
        layer_memories,
        data_size,
        output_size,
        bandwidth,
    )
except Exception:
    # script mode
    from latency_input import (
        num_layers,
        num_nodes,
        node_compute_times,
        node_memories,
        layer_memories,
        data_size,
        output_size,
        bandwidth,
    )


def all_edge_assignment(edge_idx: int = 0) -> Tuple[List[int], bool]:
    """Assign all layers to a single edge device (default node 0).

    Returns (assignment, feasible_memory)
    """
    assign = [int(edge_idx)] * num_layers
    usage = np.zeros(num_nodes, dtype=float)
    for i in range(num_layers):
        usage[edge_idx] += float(layer_memories[i])
    feasible = bool(usage[edge_idx] <= float(node_memories[edge_idx]) + 1e-9)
    return assign, feasible


def all_cloud_assignment(cloud_idx: int = None) -> Tuple[List[int], bool]:
    """Assign all layers to a single cloud device (default last node index).

    Returns (assignment, feasible_memory)
    """
    if cloud_idx is None:
        cloud_idx = num_nodes - 1
    assign = [int(cloud_idx)] * num_layers
    usage = np.zeros(num_nodes, dtype=float)
    for i in range(num_layers):
        usage[cloud_idx] += float(layer_memories[i])
    feasible = bool(usage[cloud_idx] <= float(node_memories[cloud_idx]) + 1e-9)
    return assign, feasible


def uniform_partition_indices(L: int, N: int):
    """Return contiguous, near-equal partitions using floor(i*L/N)."""
    bounds = []
    for i in range(N):
        s = (i * L) // N
        e = ((i + 1) * L) // N - 1
        if s <= e:
            bounds.append((s, e))
    return bounds


def uniform_layer_placement() -> Tuple[List[int], bool]:
    """Uniform baseline: assign contiguous near-equal blocks of layers to devices 0..N-1."""
    L, N = num_layers, num_nodes
    assignment = [0] * L
    parts = uniform_partition_indices(L, N)
    for node, (s, e) in enumerate(parts):
        for i in range(s, e + 1):
            assignment[i] = node

    # memory feasibility
    usage = np.zeros(N, dtype=float)
    for i, j in enumerate(assignment):
        usage[int(j)] += float(layer_memories[i])
    feasible = bool(np.all(usage <= np.array(node_memories, dtype=float) + 1e-9))
    return assignment, feasible


def main():
    ae, f1 = all_edge_assignment()
    ac, f2 = all_cloud_assignment()
    un, f3 = uniform_layer_placement()
    print('All-Edge assignment (node 0): feasible=', f1)
    print('All-Cloud assignment (node last): feasible=', f2)
    print('Uniform assignment (contiguous blocks): feasible=', f3)


if __name__ == '__main__':
    main()

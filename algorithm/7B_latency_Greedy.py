import math
from typing import List, Tuple

import numpy as np

try:
    # when run as module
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
    # when run as script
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


def data_transfer_time(src: int, dst: int, size_kb: float) -> float:
    """Transfer time (ms) consistent with DP implementation.
    time = size(MB)/bandwidth(GB/s) + 2.1ms; if bandwidth<0 => 0.
    """
    bw = float(bandwidth[int(src)][int(dst)])
    if bw < 0:
        return 0.0
    return float(size_kb) / 1000.0 / bw + 2.1


def greedy_layer_placement(penalty_M: float = 1e6) -> Tuple[List[int], float, bool]:
    """Greedy algorithm per paper (Algorithm 4) with robust fallback when infeasible.

    Returns (assignment, total_ms_with_penalty_if_any, feasible_memory)
    """
    # remaining memory per device (GB)
    remaining = np.array(node_memories, dtype=float)
    X = [-1] * num_layers
    T_total = 0.0
    feasible = True

    # layer 0 fixed on device 0
    X[0] = 0
    remaining[0] -= float(layer_memories[0])
    T_total += float(node_compute_times[0][0])
    prev = 0

    # loop layers 1..m-1
    for i in range(1, num_layers):
        best_j = -1
        best_cost = math.inf

        # evaluate only feasible devices first
        for j in range(num_nodes):
            if remaining[j] >= float(layer_memories[i]):
                # compute base cost for placing layer i on device j
                cost = float(node_compute_times[j][i])
                if j != prev:
                    cost += data_transfer_time(prev, j, float(data_size))
                if i == num_layers - 1 and j != 0:
                    cost += data_transfer_time(j, 0, float(output_size))
                if cost < best_cost:
                    best_cost = cost
                    best_j = j

        # if no feasible device, choose the minimal base cost among all devices and apply penalty
        if best_j == -1:
            # pick by base cost (compute + comm), ignoring memory for selection, then penalize
            tmp_best_j = 0
            tmp_best_cost = math.inf
            for j in range(num_nodes):
                cost = float(node_compute_times[j][i])
                if j != prev:
                    cost += data_transfer_time(prev, j, float(data_size))
                if i == num_layers - 1 and j != 0:
                    cost += data_transfer_time(j, 0, float(output_size))
                if cost < tmp_best_cost:
                    tmp_best_cost = cost
                    tmp_best_j = j

            # apply penalty for exceeding memory on chosen device
            mem_excess = float(layer_memories[i]) - float(remaining[tmp_best_j])
            penalty = penalty_M * max(mem_excess, 0.0)
            T_total += tmp_best_cost + penalty
            feasible = False
            X[i] = int(tmp_best_j)
            remaining[tmp_best_j] -= float(layer_memories[i])
            prev = int(tmp_best_j)
            continue

        # feasible placement on best_j
        T_total += best_cost
        X[i] = int(best_j)
        remaining[best_j] -= float(layer_memories[i])
        prev = int(best_j)

    return X, T_total, feasible


def main():
    X, total_ms, feasible = greedy_layer_placement()
    print("Greedy path for processing layers and returning output:")
    for layer, node in enumerate(X):
        print(f"Layer {layer} -> Node {node}")
    print(f"Feasible (memory): {feasible}")
    print(f"Total latency (ms): {total_ms:.3f}")

    mem_usage = np.zeros(num_nodes, dtype=float)
    for i, node in enumerate(X):
        mem_usage[int(node)] += float(layer_memories[i])
    print("\n设备内存占用（理论，GB）：")
    for j in range(num_nodes):
        print(f"  设备 {j}: {mem_usage[j]:.3f} / 可用 {float(node_memories[j]):.3f}")


if __name__ == "__main__":
    main()

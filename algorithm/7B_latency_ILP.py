"""Branch-and-Bound ILP solver for layer-to-node assignment minimizing latency.

This implements the pseudocode shown in the attachment: SolveILP with LP relaxation,
branch-and-bound, node queue, and bounding/pruning by best-known upper bound.

The implementation will try to import `pulp` to solve LP/ILP relaxations. If `pulp`
is not available, it will still run but fall back to a naive depth-first branch-and-bound
that uses a simple lower-bound heuristic (sum of remaining fastest compute times).

This script is a runnable smoke-test similar in setup to `7B_partition_latency.py`.
"""

from collections import deque
import numpy as np
import math
import time
try:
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
    # fallback for direct script execution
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

try:
    import pulp
    HAS_PULP = True
except Exception:
    HAS_PULP = False


# Problem data now imported from latency_input.py


def data_transfer_time(src, dst, data_size_bits):
    bw = bandwidth[int(src)][int(dst)]
    if bw < 0:
        return 0.0
    # bandwidth in Mbps, data_size_bits in bits -> ms
    return data_size_bits/1000.0/bw + 2.1


def solve_milp():
    """Strict MILP that matches the constraints in the provided formulation.

    Variables:
      - x[i,j] ∈ {0,1}: layer i deployed on device j
      - y[i,j,k] ∈ {0,1}: link indicator for adjacent layers i-1 (on j) -> i (on k)

    Objective:
      min sum_i,j x[i,j] * t_comp[i,j]
          + sum_{i>=1} sum_{j,k} y[i,j,k] * t_comm[j,k]
          + sum_k x[L-1,k] * t_back[k]   # final return to device 0

    Constraints:
      - x[0,0] = 1  (first layer on device 0)
      - for all i: sum_j x[i,j] = 1  (each layer exactly one device)
      - for all j: sum_i Req_i * x[i,j] ≤ Mem_j  (memory)
      - link equalities for i>=1:
          sum_k y[i,j,k] = x[i-1,j], ∀j
          sum_j y[i,j,k] = x[i,k],   ∀k
    """
    if not HAS_PULP:
        raise RuntimeError('pulp 未安装，无法构建严格 MILP。请先安装 pulp。')

    L = num_layers
    N = num_nodes

    # Precompute transfer times
    t_comm = [[data_transfer_time(j, k, data_size) for k in range(N)] for j in range(N)]
    t_back = [data_transfer_time(k, 0, output_size) if k != 0 else 0.0 for k in range(N)]

    prob = pulp.LpProblem('LLM_Latency_Min', pulp.LpMinimize)
    x = pulp.LpVariable.dicts('x', (range(L), range(N)), lowBound=0, upBound=1, cat='Binary')
    y = pulp.LpVariable.dicts('y', (range(1, L), range(N), range(N)), lowBound=0, upBound=1, cat='Binary')

    # Objective: compute + inter-layer comm + final return
    obj_terms = []
    for i in range(L):
        for j in range(N):
            obj_terms.append(float(node_compute_times[j][i]) * x[i][j])
    for i in range(1, L):
        for j in range(N):
            for k in range(N):
                obj_terms.append(float(t_comm[j][k]) * y[i][j][k])
    for k in range(N):
        obj_terms.append(float(t_back[k]) * x[L-1][k])
    prob += pulp.lpSum(obj_terms)

    # Each layer exactly one device
    for i in range(L):
        prob += pulp.lpSum(x[i][j] for j in range(N)) == 1

    # Memory capacity per device
    for j in range(N):
        prob += pulp.lpSum(float(layer_memories[i]) * x[i][j] for i in range(L)) <= float(node_memories[j])

    # First layer on device 0
    prob += x[0][0] == 1

    # Link equalities between adjacent layers
    for i in range(1, L):
        for j in range(N):
            prob += pulp.lpSum(y[i][j][k] for k in range(N)) == x[i-1][j]
        for k in range(N):
            prob += pulp.lpSum(y[i][j][k] for j in range(N)) == x[i][k]

    solver = pulp.PULP_CBC_CMD(msg=False)
    res = prob.solve(solver)
    status = pulp.LpStatus[prob.status]
    if status != 'Optimal' and status != 'Feasible':
        raise RuntimeError(f'MILP 求解失败，状态: {status}')

    # Extract assignment
    assign = {}
    for i in range(L):
        chosen = None
        for j in range(N):
            val = pulp.value(x[i][j])
            if val is not None and val > 0.5:
                chosen = j
                break
        if chosen is None:
            # Fallback to argmax
            vals = [pulp.value(x[i][j]) or 0.0 for j in range(N)]
            chosen = int(np.argmax(vals))
        assign[i] = chosen

    obj_val = pulp.value(prob.objective)
    return obj_val, assign


class BBNode:
    pass  # retained only to avoid breaking imports; no longer used


def branch_and_bound(time_limit=10.0):
    # Deprecated in favor of strict MILP; keep for backward compatibility
    return solve_milp()


def evaluate_assignment(assign):
    """Compute true latency for a full integer assignment: map layer->node.
    Includes compute times and transfer times between consecutive layers, and return transfer to node 0.
    """
    total = 0.0
    for i in range(num_layers):
        j = assign[i]
        total += node_compute_times[j][i]
        if i > 0:
            prev = assign[i-1]
            total += data_transfer_time(prev, j, data_size) if prev != j else 0.0

    # return transfer of final layer to node 0
    last = assign[num_layers-1]
    if last != 0:
        total += data_transfer_time(last, 0, output_size)
    return total


def main():
    print('Has pulp:', HAS_PULP)
    if not HAS_PULP:
        print('pulp 未安装：严格 MILP 无法运行。请先安装 pulp 再执行。')
        return
    best_obj, best_assign = solve_milp()
    print('Best latency (ms):', best_obj)
    print('Assignment:')
    for i in range(num_layers):
        print(f'  Layer {i} -> Node {best_assign[i]}')

    # 统计每个设备的显存占用（GB）
    per_device_mem = [0.0 for _ in range(num_nodes)]
    for i in range(num_layers):
        per_device_mem[best_assign[i]] += layer_memories[i]
    print('每个设备的理论显存占用 (GB):')
    for j in range(num_nodes):
        print(f'  Device {j}: {per_device_mem[j]:.3f} / {node_memories[j]:.3f}')

    # 以精确公式计算一次总延迟，便于核对
    def eval_exact(assign):
        total = 0.0
        for i in range(num_layers):
            j = assign[i]
            total += node_compute_times[j][i]
            if i > 0:
                prev = assign[i-1]
                total += data_transfer_time(prev, j, data_size)
        last = assign[num_layers-1]
        if last != 0:
            total += data_transfer_time(last, 0, output_size)
        return total

    total_latency = eval_exact(best_assign)
    print('总推理理论延迟 (ms):', total_latency)
    print('\nBranch-and-Bound result:')
    if best_assign is None:
        print('No integer solution found within time; best bound:', best_obj)
    else:
        print('Best latency (ms):', best_obj)
        for i in range(num_layers):
            print(f'Layer {i} -> Node {best_assign[i]}')
        # compute per-device memory usage
        mem_usage = np.zeros(num_nodes, dtype=float)
        for i in range(num_layers):
            mem_usage[best_assign[i]] += float(layer_memories[i])
        print('\n设备内存占用（理论，GB）:')
        for j in range(num_nodes):
            print(f'  设备 {j}: {mem_usage[j]:.3f} / 可用 {float(node_memories[j]):.3f}')
        # confirm theoretical total latency using evaluate_assignment
        total_latency = evaluate_assignment(best_assign)
        print(f'总推理理论延迟: {total_latency} ms')


if __name__ == '__main__':
    main()

import math
import random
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
	# when run as script from repository root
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
	"""Compute data transfer time between two nodes in milliseconds.

	Uses the same model as DP implementation:
	time = size(MB)/bandwidth(GB/s) + 2.1ms overhead.
	If bandwidth < 0, return 0 (co-located or ignored link).
	"""
	bw = float(bandwidth[int(src)][int(dst)])
	if bw < 0:
		return 0.0
	# size is KB; convert to MB by /1000 to stay consistent with DP code
	return float(size_kb) / 1000.0 / bw + 2.1


def evaluate_cost(assignment: List[int], penalty_M: float = 1e6) -> Tuple[float, bool]:
	"""Evaluate total latency (ms) with penalty for infeasible memory usage.

	- Compute time: sum over layers of node_compute_times[node][layer]
	- Transfer time: sum over boundaries where device changes for data_size
	- Final transfer back to node 0 of output_size
	- Feasibility: memory per node must be enough to host assigned layers
	- If infeasible: add M * total_excess_memory (GB) to the cost

	Returns (cost_with_penalty, feasible)
	"""
	# compute + transfer
	total_ms = 0.0
	for i in range(num_layers):
		node = int(assignment[i])
		total_ms += float(node_compute_times[node][i])
		if i > 0:
			prev_node = int(assignment[i - 1])
			if prev_node != node:
				total_ms += data_transfer_time(prev_node, node, float(data_size))

	# transfer output back to node 0
	last_node = int(assignment[-1])
	if last_node != 0:
		total_ms += data_transfer_time(last_node, 0, float(output_size))

	# memory feasibility
	used = np.zeros(num_nodes, dtype=float)
	for i, node in enumerate(assignment):
		used[int(node)] += float(layer_memories[i])

	excess = np.maximum(used - np.array(node_memories, dtype=float), 0.0)
	total_excess = float(np.sum(excess))
	feasible = total_excess <= 0.0

	if not feasible:
		total_ms += penalty_M * total_excess

	return total_ms, feasible


def initial_solution(seed: int = 42) -> List[int]:
	"""Build an initial solution X as per the paper's suggestion.

	- Fix layer 0 on device 0
	- For remaining layers, try to place randomly among devices that have enough remaining memory
	- If no device fits, place on the device with the most remaining memory (infeasible but allowed)
	"""
	rng = random.Random(seed)
	X = [-1] * num_layers
	X[0] = 0

	remaining = np.array(node_memories, dtype=float)
	remaining[0] -= float(layer_memories[0])

	for i in range(1, num_layers):
		candidates = [j for j in range(num_nodes) if remaining[j] >= float(layer_memories[i])]
		if candidates:
			j = rng.choice(candidates)
		else:
			# pick the least loaded (max remaining) device to minimize penalty growth
			j = int(np.argmax(remaining))
		X[i] = j
		remaining[j] -= float(layer_memories[i])

	return X


def neighbor(assignment: List[int], rng: random.Random) -> List[int]:
	"""Generate a neighbor by moving a random non-zero layer to a different random device.

	Layer 0 remains on node 0 to keep a stable rendezvous.
	"""
	L = len(assignment)
	if L <= 1:
		return assignment[:]
	i = rng.randrange(1, L)  # avoid index 0
	curr = assignment[i]
	choices = [j for j in range(num_nodes) if j != curr]
	if not choices:
		return assignment[:]
	nxt = rng.choice(choices)
	new_a = assignment[:]
	new_a[i] = int(nxt)
	return new_a


def simulated_annealing(
	T0: float = 1000.0,
	Tmin: float = 1e-2,
	alpha: float = 0.90,
	iters_per_T: int = 200,
	seed: int = 42,
	penalty_M: float = 1e6,
):
	rng = random.Random(seed)
	X = initial_solution(seed=seed)
	fX, _ = evaluate_cost(X, penalty_M=penalty_M)
	X_best = X[:]
	f_best = fX

	T = float(T0)
	while T > Tmin:
		for _ in range(iters_per_T):
			Xp = neighbor(X, rng)
			fXp, _ = evaluate_cost(Xp, penalty_M=penalty_M)
			# acceptance
			d = fXp - fX
			if d < 0 or rng.random() < math.exp(-d / T):
				X = Xp
				fX = fXp
				if fX < f_best:
					X_best = X[:]
					f_best = fX
		# cooling
		T *= alpha

	return X_best, f_best


def main():
	X_best, cost_ms = simulated_annealing()
	# compute feasibility and clean components for reporting
	cost_no_penalty, feasible = evaluate_cost(X_best, penalty_M=0.0)

	print("Optimal (SA) path for processing layers and returning output:")
	for layer, node in enumerate(X_best):
		print(f"Layer {layer} -> Node {node}")

	print(f"Feasible (memory): {feasible}")
	print(f"Total theoretical latency (no penalty): {cost_no_penalty:.3f} ms")
	if not feasible:
		print(f"Cost with penalty: {cost_ms:.3f} ms (includes infeasibility penalty)")

	# memory usage report
	mem_usage = np.zeros(num_nodes, dtype=float)
	for i, node in enumerate(X_best):
		mem_usage[int(node)] += float(layer_memories[i])
	print("\n设备内存占用（理论，GB）：")
	for j in range(num_nodes):
		print(f"  设备 {j}: {mem_usage[j]:.3f} / 可用 {float(node_memories[j]):.3f}")


if __name__ == "__main__":
	main()


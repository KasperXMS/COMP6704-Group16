import argparse
import csv
import importlib
import importlib.util
import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np

# Import shared inputs; support both package and script execution
try:
    import algorithm.latency_input as li  # when run via `python -m algorithm.experimentor`
except Exception:
    import sys
    sys.path.append(str(Path(__file__).resolve().parent))
    import latency_input as li  # when run via `python algorithm/experimentor.py`


def data_transfer_time(src: int, dst: int, size_bits: float) -> float:
    bw = float(li.bandwidth[int(src)][int(dst)])
    if bw < 0:
        return 0.0
    # bits / (Mbps*1e3) = ms
    return float(size_bits) / 1000.0 / bw + 2.1


def eval_latency(assign: List[int]) -> float:
    total = 0.0
    for i in range(li.num_layers):
        j = int(assign[i])
        total += float(li.node_compute_times[j][i])
        if i > 0:
            prev = int(assign[i - 1])
            if prev != j:
                total += data_transfer_time(prev, j, float(li.data_size))
    last = int(assign[li.num_layers - 1])
    if last != 0:
        total += data_transfer_time(last, 0, float(li.output_size))
    return total


def check_feasible(assign: List[int]) -> Tuple[bool, np.ndarray]:
    mem_usage = np.zeros(li.num_nodes, dtype=float)
    for i, j in enumerate(assign):
        mem_usage[int(j)] += float(li.layer_memories[i])
    return bool(np.all(mem_usage <= np.array(li.node_memories, dtype=float) + 1e-9)), mem_usage


def dp_solve() -> Tuple[List[int], float]:
    """Replicate DP from 7B_latency_DP but as a function using current li.* values."""
    L, N = li.num_layers, li.num_nodes
    dp = np.full((L, N), float('inf'), dtype=float)
    prev_choice: List[List[Optional[Tuple[int, np.ndarray]]]] = [[None for _ in range(N)] for _ in range(L)]

    # init: layer 0 on node 0
    dp[0, 0] = float(li.node_compute_times[0][0])
    mem0 = np.array(li.node_memories, dtype=float)
    mem0[0] -= float(li.layer_memories[0])
    for j in range(N):
        prev_choice[0][j] = (0, mem0.copy())

    for i in range(1, L):
        for j in range(N):
            # special-cased i==1: only previous k=0 (keep same behavior as original script)
            k_list = [0] if i == 1 else list(range(N))
            for k in k_list:
                prev_state = prev_choice[i - 1][k]
                if prev_state is None:
                    continue
                prev_mem = prev_state[1]
                if prev_mem[j] < float(li.layer_memories[i]):
                    continue
                # compute transfer for boundary + final return on last layer
                t_comm = 0.0
                if k != j:
                    t_comm += data_transfer_time(k, j, float(li.data_size))
                if i == L - 1 and j != 0:
                    t_comm += data_transfer_time(j, 0, float(li.output_size))
                total = dp[i - 1, k] + float(li.node_compute_times[j][i]) + t_comm
                if total < dp[i, j]:
                    dp[i, j] = total
                    new_mem = prev_mem.copy()
                    new_mem[j] -= float(li.layer_memories[i])
                    prev_choice[i][j] = (k, new_mem)

    # reconstruct
    j_end = int(np.argmin(dp[L - 1]))
    if not np.isfinite(dp[L - 1, j_end]):
        # infeasible under given constraints
        # fallback: put all remaining layers on 0 (still compute theoretical cost)
        assign = [0] * L
        return assign, float('inf')

    assign: List[int] = [j_end]
    j = j_end
    for i in range(L - 1, 0, -1):
        j = int(prev_choice[i][j][0])
        assign.append(j)
    assign.reverse()
    return assign, float(dp[L - 1, j_end])


def contiguous_segments(assign: List[int]) -> List[Tuple[int, int, int]]:
    """Convert layer->node assignment into contiguous segments (start,end,node)."""
    segs: List[Tuple[int, int, int]] = []
    start = 0
    curr = assign[0]
    for i in range(1, len(assign)):
        if assign[i] != curr:
            segs.append((start, i - 1, curr))
            start = i
            curr = assign[i]
    segs.append((start, len(assign) - 1, curr))
    return segs


@dataclass
class AlgoResult:
    name: str
    assignment: List[int]
    segments: List[Tuple[int, int, int]]
    latency_ms: float
    feasible: bool


def run_all_algorithms() -> List[AlgoResult]:
    results: List[AlgoResult] = []

    # DP (inline)
    dp_assign, dp_cost = dp_solve()
    dp_cost_exact = eval_latency(dp_assign)
    dp_feasible, _ = check_feasible(dp_assign)
    results.append(AlgoResult('DP', dp_assign, contiguous_segments(dp_assign), dp_cost_exact, dp_feasible))

    # Helper to load module from a file with a safe name
    def load_module_from(path: Path, name: str):
        spec = importlib.util.spec_from_file_location(name, str(path))
        if spec is None or spec.loader is None:
            raise ImportError(f'Cannot load {name} from {path}')
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    # ILP (load from file to support script execution)
    try:
        ilp_path = Path(__file__).resolve().parent / '7B_latency_ILP.py'
        ilp_mod = load_module_from(ilp_path, 'algo_ilp')
        best_obj, assign_map = ilp_mod.solve_milp()
        ilp_assign = [int(assign_map[i]) for i in range(li.num_layers)]
        ilp_cost = eval_latency(ilp_assign)
        ilp_feasible, _ = check_feasible(ilp_assign)
        results.append(AlgoResult('ILP', ilp_assign, contiguous_segments(ilp_assign), ilp_cost, ilp_feasible))
    except Exception as e:
        # ILP not available; record as N/A
        results.append(AlgoResult('ILP', [], [], float('nan'), False))

    # SA
    try:
        sa_path = Path(__file__).resolve().parent / '7B_latency_SA.py'
        sa_mod = load_module_from(sa_path, 'algo_sa')
        sa_assign, _ = sa_mod.simulated_annealing()
        sa_cost = eval_latency(sa_assign)
        sa_feasible, _ = check_feasible(sa_assign)
        results.append(AlgoResult('SA', sa_assign, contiguous_segments(sa_assign), sa_cost, sa_feasible))
    except Exception:
        results.append(AlgoResult('SA', [], [], float('nan'), False))

    # Greedy
    try:
        gr_path = Path(__file__).resolve().parent / '7B_latency_Greedy.py'
        gr_mod = load_module_from(gr_path, 'algo_greedy')
        gr_assign, _, _ = gr_mod.greedy_layer_placement()
        gr_cost = eval_latency(gr_assign)
        gr_feasible, _ = check_feasible(gr_assign)
        results.append(AlgoResult('Greedy', gr_assign, contiguous_segments(gr_assign), gr_cost, gr_feasible))
    except Exception:
        results.append(AlgoResult('Greedy', [], [], float('nan'), False))

    # Uniform (baseline)
    try:
        base_path = Path(__file__).resolve().parent / '7B_latency_Baselines.py'
        base_mod = load_module_from(base_path, 'algo_baselines_uniform')
        uni_assign, uni_feasible = base_mod.uniform_layer_placement()
        uni_cost = eval_latency(uni_assign)
        results.append(AlgoResult('Uniform', uni_assign, contiguous_segments(uni_assign), uni_cost, uni_feasible))
    except Exception:
        results.append(AlgoResult('Uniform', [], [], float('nan'), False))

    # All-Edge & All-Cloud baselines
    try:
        base_path = Path(__file__).resolve().parent / '7B_latency_Baselines.py'
        base_mod = load_module_from(base_path, 'algo_baselines')
        ae_assign, ae_feasible = base_mod.all_edge_assignment(edge_idx=0)
        ae_cost = eval_latency(ae_assign)
        results.append(AlgoResult('All-Edge', ae_assign, contiguous_segments(ae_assign), ae_cost, ae_feasible))

        ac_assign, ac_feasible = base_mod.all_cloud_assignment()  # default last node
        ac_cost = eval_latency(ac_assign)
        results.append(AlgoResult('All-Cloud', ac_assign, contiguous_segments(ac_assign), ac_cost, ac_feasible))
    except Exception:
        results.append(AlgoResult('All-Edge', [], [], float('nan'), False))
        results.append(AlgoResult('All-Cloud', [], [], float('nan'), False))

    return results


def format_segments(segs: List[Tuple[int, int, int]]) -> str:
    return ' | '.join([f"[{s}-{e}]@{n}" for (s, e, n) in segs])


def sweep_node4(bw_values: List[int]) -> Dict[str, List[Dict]]:
    base = np.array(li.bandwidth, dtype=float)
    out: List[Dict] = []
    for val in bw_values:
        bw = base.copy()
        # set 4<->others to val, keep others unchanged
        for k in range(li.num_nodes):
            if k != 4:
                bw[4][k] = float(val)
                bw[k][4] = float(val)
        bw[0][0] = bw[1][1] = bw[2][2] = bw[3][3] = bw[4][4] = -1.0

        li.bandwidth = bw
        results = run_all_algorithms()
        out.append({
            'setting': f'node4_bw={val}',
            'bandwidth_matrix': bw.tolist(),
            'algorithms': [
                {
                    'algo': r.name,
                    'latency_ms': r.latency_ms,
                    'feasible': r.feasible,
                    'assignment': r.assignment,
                    'segments': r.segments,
                } for r in results
            ]
        })
    return {'node4_sweep': out}


def sweep_global(bw_values: List[int]) -> Dict[str, List[Dict]]:
    out: List[Dict] = []
    for val in bw_values:
        bw = np.full((li.num_nodes, li.num_nodes), float(val), dtype=float)
        for i in range(li.num_nodes):
            bw[i][i] = -1.0
        li.bandwidth = bw
        results = run_all_algorithms()
        out.append({
            'setting': f'global_bw={val}',
            'bandwidth_matrix': bw.tolist(),
            'algorithms': [
                {
                    'algo': r.name,
                    'latency_ms': r.latency_ms,
                    'feasible': r.feasible,
                    'assignment': r.assignment,
                    'segments': r.segments,
                } for r in results
            ]
        })
    return {'global_sweep': out}


def save_results(all_groups: Dict[str, List[Dict]], out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    # JSON
    json_path = out_dir / 'experiment_results.json'
    with open(json_path, 'w') as f:
        json.dump(all_groups, f, indent=2)

    # CSV (flatten)
    csv_path = out_dir / 'experiment_results.csv'
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['group', 'setting', 'algo', 'latency_ms', 'feasible', 'segments', 'assignment'])
        for group, items in all_groups.items():
            for item in items:
                setting = item['setting']
                for algo in item['algorithms']:
                    writer.writerow([
                        group,
                        setting,
                        algo['algo'],
                        f"{algo['latency_ms']:.6f}" if isinstance(algo['latency_ms'], (int, float)) else algo['latency_ms'],
                        algo['feasible'],
                        ' | '.join([f"[{s}-{e}]@{n}" for (s, e, n) in algo['segments']]) if algo['segments'] else '',
                        ' '.join(map(str, algo['assignment'])) if algo['assignment'] else '',
                    ])
    return json_path, csv_path


def print_summary(all_groups: Dict[str, List[Dict]]):
    print('\n========== 实验结果汇总 =========')
    for group, items in all_groups.items():
        print(f"\n--- {group} ---")
        for item in items:
            print(f"\nSetting: {item['setting']}")
            for algo in item['algorithms']:
                segs = ' | '.join([f"[{s}-{e}]@{n}" for (s, e, n) in algo['segments']]) if algo['segments'] else 'N/A'
                print(f"  {algo['algo']}: {algo['latency_ms']:.3f} ms, feasible={algo['feasible']}, segments: {segs}")


def main():
    parser = argparse.ArgumentParser(description='Run bandwidth sweep experiments for 4 algorithms (DP/ILP/SA/Greedy).')
    parser.add_argument('--out', type=str, default='algorithm/outputs', help='Output directory for JSON/CSV')
    parser.add_argument('--run', type=str, default='both', choices=['node4', 'global', 'both'], help='Which sweep to run')
    parser.add_argument('--node4', type=str, default='500,100,50,10,5,1', help='Node-4 sweep values (Mbps), comma-separated')
    parser.add_argument('--global', dest='global_vals', type=str, default='950,500,100,50,10,5,1', help='Global sweep values (Mbps), comma-separated')
    args = parser.parse_args()

    node4_vals = [int(x) for x in args.node4.split(',') if x]
    global_vals = [int(x) for x in args.global_vals.split(',') if x]

    all_groups: Dict[str, List[Dict]] = {}
    if args.run in ('node4', 'both'):
        all_groups.update(sweep_node4(node4_vals))
    if args.run in ('global', 'both'):
        all_groups.update(sweep_global(global_vals))

    json_path, csv_path = save_results(all_groups, Path(args.out))
    print_summary(all_groups)
    print(f"\nSaved: {json_path}\nSaved: {csv_path}")


if __name__ == '__main__':
    main()




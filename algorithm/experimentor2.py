import argparse
import importlib.util
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import matplotlib.pyplot as plt


# Load shared latency_input as a live module (supports script mode)
try:
    import algorithm.latency_input as li
except Exception:
    import sys
    sys.path.append(str(Path(__file__).resolve().parent))
    import latency_input as li


def load_module_from(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f'Cannot load {name} from {path}')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# Reuse algorithms and evaluators from experimentor.py
_exp_path = Path(__file__).resolve().parent / 'experimentor.py'
exp = load_module_from(_exp_path, 'algo_experimentor_base')


@dataclass
class DeviceSet:
    name: str
    node_types: List[str]  # e.g., ["d1","d1","d2","d2","d3"]


def build_node_matrices(node_types: List[str]) -> Tuple[np.ndarray, np.ndarray]:
    """Build node_compute_times (N x L) and node_memories (N) from symbolic types.

    Mapping follows latency_input:
    - d1 -> device_1 compute vector, memory 14
    - d2 -> device_2 compute vector, memory 29
    - d3 -> device_3 compute vector, memory 22
    """
    # Extract base vectors by matching in li.node_compute_times composition
    # Known: device_1, device_2, device_3 are already defined in latency_input module scope
    device_1 = np.array(li.node_compute_times[0])  # first row is device_1
    device_2 = np.array(li.node_compute_times[2])  # third row is device_2
    device_3 = np.array(li.node_compute_times[4])  # fifth row is device_3

    L = device_1.shape[0]
    rows = []
    mems = []
    for t in node_types:
        if t == 'd1':
            rows.append(device_1)
            mems.append(14.0)
        elif t == 'd2':
            rows.append(device_2)
            mems.append(29.0)
        elif t == 'd3':
            rows.append(device_3)
            mems.append(22.0)
        else:
            raise ValueError(f'Unknown node type: {t}')
    return np.vstack(rows), np.array(mems, dtype=float)


def uniform_bandwidth(n: int, val_mbps: float) -> np.ndarray:
    bw = np.full((n, n), float(val_mbps), dtype=float)
    for i in range(n):
        bw[i][i] = -1.0
    return bw


def run_for_device_sets(device_sets: List[DeviceSet], global_bw: float) -> Dict[str, List[Dict]]:
    results_by_set: Dict[str, List[Dict]] = {}
    for ds in device_sets:
        # Override li.* for this run
        node_times, node_mems = build_node_matrices(ds.node_types)
        li.num_nodes = int(len(ds.node_types))
        li.node_compute_times = node_times
        li.node_memories = node_mems
        li.bandwidth = uniform_bandwidth(li.num_nodes, global_bw)

        alg_results = exp.run_all_algorithms()
        # Serialize results
        results_by_set[ds.name] = [
            {
                'algo': r.name,
                'latency_ms': r.latency_ms,
                'feasible': r.feasible,
                'assignment': r.assignment,
                'segments': r.segments,
            }
            for r in alg_results
        ]
    return results_by_set


def plot_bars(results_by_set: Dict[str, List[Dict]], out_path: Path, include_algos: List[str] = None):
    """Plot grouped bars with x-axis as device sets and groups as methods (algorithms)."""
    # Determine algorithm order across all sets
    all_algos = []
    for items in results_by_set.values():
        for it in items:
            if it['algo'] not in all_algos:
                all_algos.append(it['algo'])
    pref = ['DP', 'ILP', 'SA', 'Greedy', 'Uniform', 'All-Edge', 'All-Cloud']
    algo_order = [a for a in pref if a in all_algos] + [a for a in all_algos if a not in pref]
    if include_algos:
        algo_order = [a for a in algo_order if a in include_algos]

    # X axis is device sets (preserve insertion order)
    set_names = list(results_by_set.keys())
    x_pos = np.arange(len(set_names))

    n_algos = len(algo_order)
    width = 0.8 / max(n_algos, 1)

    plt.figure(figsize=(10, 5))

    # Fixed color mapping to align with other experiments
    color_map = {
        'DP': '#1f77b4',        # blue
        'ILP': 'green',
        'SA': 'red',
        'Greedy': 'orange',
        'Uniform': 'gray',      # baseline
        'All-Edge': 'purple',   # baseline
        'All-Cloud': 'brown',   # baseline
    }

    # For each algorithm, collect ys across sets and draw one bar per set
    for a_idx, algo in enumerate(algo_order):
        ys = []
        feas_flags = []
        for set_name in set_names:
            items = results_by_set[set_name]
            m = {it['algo']: (it['latency_ms'], it.get('feasible', True)) for it in items}
            val, feas = m.get(algo, (np.nan, True))
            ys.append(val)
            feas_flags.append(feas)
        # center the group around x-position by shifting bars
        shift = (a_idx - (n_algos - 1) / 2.0) * width
        color = color_map.get(algo, None)
        bar_container = plt.bar(x_pos + shift, ys, width=width, label=algo, color=color)
        # For infeasible results, render the bar as hollow with dashed outline
        for rect, yv, feas in zip(bar_container.patches, ys, feas_flags):
            if not feas and not np.isnan(yv):
                # Preserve the color for the edge, remove fill, and use dashed outline
                fc = rect.get_facecolor()
                rect.set_facecolor('none')
                rect.set_edgecolor(fc)
                rect.set_linewidth(2.0)
                rect.set_linestyle('--')

    plt.xticks(x_pos, set_names)
    plt.ylabel('Latency (ms)')
    plt.title('Latency by Device Sets (Global Bandwidth Fixed)\n(Infeasible: hollow dashed)')
    plt.grid(True, axis='y', linestyle='--', alpha=0.4)
    plt.legend(title='Method')
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description='Experimentor2: Compare method latencies across device sets at fixed global bandwidth (50 Mbps).')
    parser.add_argument('--out', type=str, default='algorithm/outputs/exp2', help='Output directory')
    parser.add_argument('--bw', type=float, default=50.0, help='Global bandwidth (Mbps)')
    args = parser.parse_args()

    # Define 4 device sets (you can adjust types as needed)
    device_sets = [
        DeviceSet('Edge-Heavy', ['d1', 'd1', 'd1', 'd2', 'd2']),
        DeviceSet('Balanced',   ['d1', 'd2', 'd2', 'd3', 'd3']),
        DeviceSet('Cloud-Heavy',['d3', 'd3', 'd3', 'd2', 'd2']),
        DeviceSet('Mixed 3-Node',   ['d1', 'd2', 'd3']),
    ]

    results_by_set = run_for_device_sets(device_sets, global_bw=args.bw)

    # Save JSON summary
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / 'experimentor2_results.json', 'w') as f:
        json.dump(results_by_set, f, indent=2)

    # Plot grouped bars
    plot_bars(results_by_set, out_dir / 'latency_bar.png')
    print(f'Saved: {out_dir / "experimentor2_results.json"}')
    print(f'Saved: {out_dir / "latency_bar.png"}')


if __name__ == '__main__':
    main()

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple, Set

import matplotlib.pyplot as plt


def load_results(json_path: Path) -> Dict:
	with open(json_path, 'r') as f:
		return json.load(f)


def parse_setting_value(setting: str) -> float:
	"""Parse numeric bandwidth value from setting string like 'node4_bw=500' or 'global_bw=950'."""
	if '=' in setting:
		try:
			return float(setting.split('=')[-1])
		except Exception:
			return float('nan')
	return float('nan')


def collect_series(items: List[Dict], exclude: Set[str] = set()) -> Tuple[List[str], Dict[str, List[float]]]:
	"""Return x tick labels (descending) and a dict algo->y_values aligned to labels.

	Note: We treat x as categorical for even spacing; labels are sorted by numeric value descending.
	"""
	# build map from x to per-algo latency
	x_to_alg: Dict[float, Dict[str, float]] = {}
	algos: set = set()
	for item in items:
		x = parse_setting_value(item['setting'])
		if math.isnan(x):
			continue
		if x not in x_to_alg:
			x_to_alg[x] = {}
		for algo in item['algorithms']:
			name = algo['algo']
			if name in exclude:
				continue
			val = algo['latency_ms']
			if isinstance(val, (int, float)) and not math.isnan(val):
				x_to_alg[x][name] = float(val)
				algos.add(name)

	# sort keys by numeric value descending, then convert to string labels
	x_sorted_vals = sorted(x_to_alg.keys(), reverse=True)  # high->low
	labels = [str(int(v)) if float(v).is_integer() else str(v) for v in x_sorted_vals]

	series: Dict[str, List[float]] = {name: [] for name in sorted(algos)}
	for x in x_sorted_vals:
		row = x_to_alg[x]
		for name in series.keys():
			series[name].append(row.get(name, float('nan')))
	return labels, series


def plot_group(title: str, xlabel: str, labels: List[str], series: Dict[str, List[float]], out_path: Path):
	plt.figure(figsize=(8, 5))
	markers = ['o', 's', '^', 'D', 'v', 'x']
	x_pos = list(range(len(labels)))
	# Fixed color mapping consistent with experimentor2
	color_map = {
		'DP': '#1f77b4',        # blue
		'ILP': 'green',
		'SA': 'red',
		'Greedy': 'orange',
		'Uniform': 'gray',
		'All-Edge': 'purple',
		'All-Cloud': 'brown',
	}
	for idx, (name, ys) in enumerate(series.items()):
		color = color_map.get(name, None)
		plt.plot(x_pos, ys, marker=markers[idx % len(markers)], label=name, color=color)
	plt.title(title)
	plt.xlabel(xlabel + ' (Mbps)')
	plt.ylabel('Latency (ms)')
	plt.grid(True, linestyle='--', alpha=0.4)
	plt.legend()
	plt.xticks(x_pos, labels)
	out_path.parent.mkdir(parents=True, exist_ok=True)
	plt.tight_layout()
	plt.savefig(out_path)
	plt.close()


def main():
	parser = argparse.ArgumentParser(description='Visualize experiment results from experiment_results.json')
	parser.add_argument('--in', dest='input_json', type=str, default='algorithm/outputs/experiment_results.json', help='Path to experiment_results.json')
	parser.add_argument('--out', dest='out_dir', type=str, default='algorithm/outputs/plots', help='Directory to save plots')
	parser.add_argument('--no-uniform', dest='no_uniform', action='store_true', help='Hide Uniform baseline from plots (deprecated: use --no-baselines)')
	parser.add_argument('--no-baselines', dest='no_baselines', action='store_true', help='Hide all baselines (Uniform, All-Edge, All-Cloud) from plots')
	args = parser.parse_args()

	input_json = Path(args.input_json)
	out_dir = Path(args.out_dir)
	data = load_results(input_json)

	# Compute exclusion set
	exclude = set()
	if args.no_baselines:
		exclude.update({'Uniform', 'All-Edge', 'All-Cloud'})
	elif args.no_uniform:
		exclude.update({'Uniform'})

	# Node 4 sweep
	if 'node4_sweep' in data and data['node4_sweep']:
		labels, series = collect_series(data['node4_sweep'], exclude=exclude)
		if labels:
			plot_group('Node 4 Link Bandwidth Sweep', 'Node4<->Others Bandwidth', labels, series, out_dir / 'node4_sweep.png')

	# Global sweep
	if 'global_sweep' in data and data['global_sweep']:
		labels, series = collect_series(data['global_sweep'], exclude=exclude)
		if labels:
			plot_group('Global Uniform Bandwidth Sweep', 'Global Bandwidth', labels, series, out_dir / 'global_sweep.png')

	print(f'Plots saved to {out_dir}')


if __name__ == '__main__':
	main()


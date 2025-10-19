import numpy as np

# Shared input data for latency optimization problems (DP / ILP)
# Keep identical to original scripts for consistency.

np.random.seed(0)

# topology sizes
num_layers = 34
num_nodes = 5

# compute times per node per layer
# device_1: Orinnx; device_2: AGX Orin; device_3: rtx3090;
device_1 = [0.476, 5.759, 6.402, 6.133, 6.333, 5.662, 6.071, 6.056, 5.691, 6.029, 5.955, 6.012, 6.09, 6.15, 5.979, 6.095, 5.981, 5.981, 5.84, 6.074, 6.218, 6.052, 5.625, 5.985, 5.912, 6.145, 6.063, 6.027, 6.082, 6.067, 6.019, 6.016, 6.093, 0.594 + 4.888]
device_2 = [0.627, 5.498, 5.48, 5.454, 5.402, 5.376, 5.36, 5.439, 5.357, 5.261, 5.207, 5.25, 5.276, 5.27, 5.334, 5.242, 5.288, 5.226, 5.22, 5.16, 5.211, 5.206, 5.167, 5.168, 5.158, 5.229, 5.23, 5.164, 5.199, 5.272, 5.201, 5.304, 5.255, 0.885 + 3.597]
device_3 = [0.077, 0.766, 0.819, 0.797, 0.804, 0.798, 0.784, 0.801, 0.782, 0.779, 0.832, 0.799, 0.793, 0.788, 0.79, 0.78, 0.783, 0.761, 0.815, 0.8, 0.797, 0.788, 0.784, 0.779, 0.781, 0.817, 0.818, 0.798, 0.783, 0.785, 0.783, 0.783, 0.782, 0.201 + 0.447]

node_compute_times = np.array([device_2, device_2, device_1, device_1, device_3])

# node memories (GB)
node_memories = np.array([29, 29, 14, 14, 22], dtype=np.float32)

# per-layer memory (GB)
layer_memories = np.array([0.488] + [0.754]*32 + [1.526e-05 + 0.488])

# sizes (bits)
data_size = 4*4096*4*8
output_size = 4*32000*4*8

# network bandwidth (Mbps)
# 5 nodes: 0, 1, 2, 3, 4
# node 4 from and to others: 100Mbps; other nodes: 950Mbps
bandwidth = np.array([
    [-1, 950, 950, 950, 100],
    [950, -1, 950, 950, 100],
    [950, 950, -1, 950, 100],
    [950, 950, 950, -1, 100],
    [100, 100, 100, 100, -1],
])

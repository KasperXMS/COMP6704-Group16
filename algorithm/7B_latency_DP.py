import numpy as np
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

# 数据传输时间计算函数 ms
def data_transfer_time(src, dst, data_size):
    bandwidth_src_dst = bandwidth[int(src)][int(dst)]
    if bandwidth_src_dst < 0:
        return 0
    return data_size/1000/bandwidth_src_dst + 2.1# ms  

# 初始化动态规划表
dp = np.full((num_layers, num_nodes), float('inf'))
choices = np.full((num_layers, num_nodes), None, dtype=object)  # 记录选择和内存状态


# # 更新每层的初始状态
# for j in range(num_nodes):
#     if node_memories[j] >= layer_memories[0]:
#         dp[0][j] = node_compute_times[j][0]
#         nodes_memories_tmp = node_memories.copy()
#         nodes_memories_tmp[j] = nodes_memories_tmp[j] - layer_memories[0]
#         choices[0][j] = (j, nodes_memories_tmp)
#         print("choices[{}][{}]: ({},{})".format(0, j, j, nodes_memories_tmp))

#强制为起始节点
dp[0][0] = node_compute_times[0][0]
nodes_memories_tmp = node_memories.copy()
nodes_memories_tmp[0] = nodes_memories_tmp[0] - layer_memories[0]
for j in range(num_nodes):  
    choices[0][j] = (j, nodes_memories_tmp)
    print("choices[{}][{}]: ({},{})".format(0, j, j, nodes_memories_tmp))

# 动态规划填表
for i in range(1, num_layers):
    for j in range(num_nodes):
        if i == 1:
            k = 0 # 强制为起始节点
            if choices[i-1][k] is None or choices[i-1][k][1][j] < layer_memories[i]: # 检查节点内存是否足够当前层
                continue
            transfer_time = data_transfer_time(k, j, data_size) if k != j else 0
            total_time = dp[i-1][k] + node_compute_times[j][i] + transfer_time
            if total_time < dp[i][j]:
                dp[i][j] = total_time
                tmp = choices[i-1][k][1].copy()
                tmp[j] = tmp[j] - layer_memories[i]
                choices[i][j] = (k, tmp) # 更新选择和内存状态
                print("choices[{}][{}]: ({},{})".format(i, j, k, tmp))
            continue
        for k in range(num_nodes):
            if choices[i-1][k] is None or choices[i-1][k][1][j] < layer_memories[i]: # 检查节点内存是否足够当前层
                continue
            if i == (num_layers - 1): # 回传到第一个节点的时间考虑
                transfer_time = data_transfer_time(k, j, data_size) if k != j else 0
                transfer_back_time = data_transfer_time(j, 0, output_size) if j != 0 else 0
                transfer_time = transfer_back_time + transfer_time
            else:
                transfer_time = data_transfer_time(k, j, data_size) if k != j else 0
            
            total_time = dp[i-1][k] + node_compute_times[j][i] + transfer_time
            if total_time < dp[i][j]:
                dp[i][j] = total_time
                tmp = choices[i-1][k][1].copy()
                tmp[j] = tmp[j] - layer_memories[i]
                choices[i][j] = (k, tmp) # 更新选择和内存状态
                print("choices[{}][{}]: ({},{})".format(i, j, k, tmp))
          
                
                


final_times = dp[-1]

min_time = np.min(final_times)
min_node = np.argmin(final_times)

# 回溯以找出分配方案
path = [min_node]
for i in range(num_layers - 1, 0, -1):
    min_node = choices[i][min_node][0]
    path.append(min_node)

# 输出最优路径和最小总执行时间
path.reverse()
print("Optimal path for processing layers and returning output:")
for layer, node in enumerate(path):
    print(f"Layer {layer} -> Node {node}")
print(f"Minimum total execution time including return: {min_time} miliseconds")

# 统计每个设备的理论内存占用
mem_usage = np.zeros(num_nodes, dtype=float)
for i, node in enumerate(path):
    mem_usage[node] += float(layer_memories[i])
print("\n设备内存占用（理论，GB）：")
for j in range(num_nodes):
    print(f"  设备 {j}: {mem_usage[j]:.3f} / 可用 {float(node_memories[j]):.3f}")

# 再次确认总理论延迟（与 min_time 一致，这里保留输出）
print(f"总推理理论延迟: {min_time} ms")

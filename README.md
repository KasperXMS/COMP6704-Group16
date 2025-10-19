# COMP6704 Group Assignment -- Group 16

## Environment Requirement

To run the code, the following component is required:

Python == 3.8

torch == 2.0.1

numpy == 1.22

tqdm

pympler

sentencepiece



## Run the code

### Partition Algorithm

- The codes of algorithms is in `algorithm` directory.
- Before running the algorithms, you should define all the device, model and network configurations in `latency_input.py`.
- You can either run one of the algorithm, or run `experimentor.py` (impact of bandwidth) and `experimentor2.py` (comparisonn with baselines) for all algorithms at once.


### Distributed Inference

- Ensure **all** participated devices are in the **same network**.
- Open the directory `/llama-distributed-inference` **on all devices**.
- For **worker node**, check the start of the file `worker.py`  to ensure that the environment variables `GLOO_SOCKET_NAME` ,  `TP_SOCKET_NAME` are correctly configured as the **name of the network interface**, and `MASTER_ADDR` and `MASTER_PORT` as the correct master node's info.
  - For **master node**, check the file `master.py`.
  - Also, check the initialization of RPC are correctly configured with right device rank and world size.
- Ensure all **model weights** are correctly placed in the designated directory **on all devices**.
- run `master.py` on **master node**.
- run `worker.py` on **worker node**.



### Model Partitioner and Distributer

- Open the directory `/utils/partitioner`
- Ensure the base model weight exists in the specified path.
- run `partition_latency.py` for automatic LLaMA-2-7b-chat model partition, model distribution and code distribution. You need to add the following arguments: `-p` for partitioning the model, `-c` for code generation. and `-d` for deployment.

Modify the code `partition_latency.py` for customized need.
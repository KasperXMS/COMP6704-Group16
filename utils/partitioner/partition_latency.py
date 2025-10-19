import time
import torch
from pathlib import Path
import os
import subprocess
import concurrent.futures
import datetime
import argparse

def username_mapping(code: str):
    if int(code) == 132:
        return "zmj"

    elif int(code) in [119, 121]:
        return "super"
    
    elif int(code) == 138:
        return "edge_sxm1"
    
    else:
        return "edge"

class LLaMAPartitioner13B:

    def __init__(self, breakpoint) -> None:
        self.checkpoints_dir = "../../llama-2-13b-chat"
        self.part_type = ['upperhalf', 'lowerhalf']
        self.d0_keyword = ['w1', 'w3', 'wq', 'wk', 'wv']
        self.d1_keyword = ['w2', 'wo']
        self.breakpoint = breakpoint

    def partition(self):
        for part in (0, 1):
            checkpoints = sorted(Path(self.checkpoints_dir).glob("*.pth"))
            assert len(checkpoints) > 0, f"no checkpoint files found in {self.checkpoints_dir}"
            ckpt_path = checkpoints[part]
            print(f'Loading checkpoint "{ckpt_path}"')
            checkpoint = torch.load(ckpt_path, map_location="cpu")
            keys = checkpoint.keys()

            for i in range(0, len(self.breakpoint) - 1):
                new_state_dict = {}
                if i == 0:
                    new_state_dict['tok_embeddings.weight'] = checkpoint['tok_embeddings.weight']
                for key in keys:
                    if key.startswith('layers') and self.breakpoint[i] <= int(key.split('.')[1]) + 1 < self.breakpoint[i+1]:
                        new_state_dict[key] = checkpoint[key]

                torch.save(new_state_dict, f'shard_{i}_{self.part_type[part]}.pth')


            new_state_dict = {}
            new_state_dict['norm.weight'] = checkpoint['norm.weight']
            new_state_dict['output.weight'] = checkpoint['output.weight']
            torch.save(new_state_dict, f'shard_{len(self.breakpoint) - 1}_{self.part_type[part]}.pth')


    def concatenate(self):
        for i in range(len(self.breakpoint)):
            new_state_dict = {}
            upper_weight = torch.load(f"./shard_{i}_upperhalf.pth", map_location="cpu")
            lower_weight = torch.load(f"./shard_{i}_lowerhalf.pth", map_location="cpu")
            keys = upper_weight.keys()
            for key in keys:
                if key.startswith('layers'):
                    if key.split('.')[3] in self.d0_keyword:
                        new_state_dict[key] = torch.cat((upper_weight[key], lower_weight[key]), 0)
                    elif key.split('.')[3] in self.d1_keyword:
                        new_state_dict[key] = torch.cat((upper_weight[key], lower_weight[key]), 1)
                    else:
                        if not torch.equal(upper_weight[key], lower_weight[key]):
                            print(f"{key} has diffenrent value in the partitions!")
                        new_state_dict[key] = upper_weight[key]
                else:
                    if key == 'tok_embeddings.weight':
                        new_state_dict[key] = torch.cat((upper_weight[key], lower_weight[key]), 1)
                    elif key == 'output.weight':
                        new_state_dict[key] = torch.cat((upper_weight[key], lower_weight[key]), 0)
                    else:
                        if not torch.equal(upper_weight[key], lower_weight[key]):
                            print(f"{key} has diffenrent value in the partitions!")
                        new_state_dict[key] = upper_weight[key]
            try:
                torch.save(new_state_dict, f'shard{i}.pth')
                os.system(f"rm shard_{i}_*")
                
            except Exception:
                raise Exception
            

    def execute_all(self):
        self.partition()
        self.concatenate()

class LLaMAPartitioner7B:

    def __init__(self, breakpoint) -> None:
        self.checkpoints_dir = "../../llama-2-7b-chat"
        self.breakpoint = breakpoint

    def partition(self):
        checkpoints = sorted(Path(self.checkpoints_dir).glob("*.pth"))
        assert len(checkpoints) > 0, f"no checkpoint files found in {self.checkpoints_dir}"
        ckpt_path = checkpoints[0]
        print(f'Loading checkpoint "{ckpt_path}"')
        checkpoint = torch.load(ckpt_path, map_location="cpu")
        keys = checkpoint.keys()

        for i in range(0, len(self.breakpoint)):
            new_state_dict = {}
            if i == 0:
                new_state_dict['tok_embeddings.weight'] = checkpoint['tok_embeddings.weight']
            for key in keys:
                if key.startswith('layers') and self.breakpoint[i] <= int(key.split('.')[1]) + 1 < self.breakpoint[i+1]:
                    new_state_dict[key] = checkpoint[key]

            torch.save(new_state_dict, f'shard{i}.pth')


        new_state_dict = {}
        new_state_dict['norm.weight'] = checkpoint['norm.weight']
        new_state_dict['output.weight'] = checkpoint['output.weight']
        torch.save(new_state_dict, f'shard{len(self.breakpoint) - 1}.pth')

class SCPCopier:
    def __init__(self, shard_dir: str, distribution_list: list) -> None:
        self.shard_dir = shard_dir
        self.distribution_list = distribution_list

    def copy_model(self):
        for i in range(0, len(self.distribution_list)):
            hostname = "192.168.1." + self.distribution_list[i]
            filename = f"shard{i}.pth"
            username = username_mapping(self.distribution_list[i])
            command = f"scp {os.path.join(self.shard_dir, filename)} {username}@{hostname}:/home/{username}/llama/llama-2-7b-chat-sharded/"
            os.system(command)

    def copy_stage(self):
        for i in range(0, len(self.distribution_list)):
            hostname = "192.168.1." + self.distribution_list[i]
            filename = f"stages.py"
            username = username_mapping(self.distribution_list[i])
            command = f"scp {os.path.join(self.shard_dir, filename)} {username}@{hostname}:/home/{username}/llama/llama-distributed-inference/nodes_2_modified/"
            os.system(command)

    def copy_master(self):
        hostname = "192.168.1." + self.distribution_list[0]
        filename = f"master_node.py"
        username = username_mapping(self.distribution_list[0])
        command = f"scp {os.path.join(self.shard_dir, filename)} {username}@{hostname}:/home/{username}/llama/llama-distributed-inference/"
        os.system(command)

    def copy_worker(self, code_generator):
        for i in range(0, len(self.distribution_list)):
            code_generator.worker(i)
            hostname = "192.168.1." + self.distribution_list[i]
            filename = f"worker_node_{i}.py"
            username = username_mapping(self.distribution_list[i])
            command = f"scp {os.path.join(self.shard_dir, filename)} {username}@{hostname}:/home/{username}/llama/llama-distributed-inference/"
            os.system(command)
            
class CodeGenerator:
    def __init__(self, distribution_list, master_ip_addr: str) -> None:
        self.dlist = distribution_list
        self.master_ip = master_ip_addr
        self.worker_dict = {}
        worker_idx = 1
        for i in range(len(self.dlist)):
            if self.dlist[i] not in self.worker_dict:
                self.worker_dict[self.dlist[i]] = "worker" + str(worker_idx)
                worker_idx += 1


    def test(self, path: str):
        with open(path, "r") as f:
            base = f.readlines()
            f.close()
            for i, line in enumerate(base):
                if line.find("{}") > -1:
                    print(i)

    def master_throughput(self) -> None:
        base = ""
        try:
            f = open("master_throughput_base.py", "r")
            base = f.readlines()
            f.close()

            model_rrefs = ""
            for i in range(1, len(self.dlist) + 1):
                if i > 1:
                    model_rrefs += "\t\t"
                model_rrefs += f"self.p{i}_rref = rpc.remote(\"{self.worker_dict[self.dlist[i-1]]}\", stages.Shard{i-1}, args=(args,))\n"

            forwarding_rrefs = "out0_rref = self.p1_rref.remote().forward(x_rref, start_pos)\n"
            for i in range(1, (len(self.dlist)) - 1):
                forwarding_rrefs += f"\t\t\t\tout{i}_rref = self.p{i+1}_rref.remote().forward(out{i-1}_rref, start_pos)\n"

            forwarding_rrefs += f"\t\t\t\tout.append(self.p{len(self.dlist)}_rref.rpc_async().forward(out{len(self.dlist) - 2}_rref))\n"

            base[32] = base[32].format('"' + self.master_ip + '"')
            base[43] = base[43].format(model_rrefs)
            base[51] = base[51].format(forwarding_rrefs)
            base[170] = base[170].format(len(self.worker_dict) + 1)
            base = "".join(base)

            try:
                f = open("master_node.py", "w")
                f.write(base)
                f.close()
            except IOError:
                print("Master code generation failed!")

        except FileNotFoundError:
            print("Base code file not found!")

    def master_latency(self) -> None:
        base = ""
        try:
            f = open("master_latency_base.py", "r")
            base = f.readlines()
            f.close()

            model_rrefs = ""
            for i in range(1, len(self.dlist) + 1):
                if i > 1:
                    model_rrefs += "\t\t"
                model_rrefs += f"self.p{i}_rref = rpc.remote(\"worker{i}\", stages.Shard{i-1}, args=(args,))\n"

            forwarding_rrefs = "out0_rref = self.p1_rref.remote().forward(tokens.cpu(), start_pos)\n"
            for i in range(1, (len(self.dlist)) - 1):
                forwarding_rrefs += f"\t\t\tout{i}_rref = self.p{i+1}_rref.remote().forward(out{i-1}_rref, start_pos)\n"

            forwarding_rrefs += f"\t\t\tout = self.p{len(self.dlist)}_rref.rpc_sync().forward(out{len(self.dlist) - 2}_rref)\n"

            base[30] = base[30].format('"' + self.master_ip + '"')
            base[41] = base[41].format(model_rrefs)
            base[45] = base[45].format(forwarding_rrefs)
            base[162] = base[162].format(len(self.dlist)+1)
            base = "".join(base)

            try:
                f = open("master_node.py", "w")
                f.write(base)
                f.close()
            except IOError:
                print("Master code generation failed!")

        except FileNotFoundError:
            print("Base code file not found!")

    def worker(self, idx) -> None:
        try:
            f = open("worker_base.py", 'r')
            base = f.readlines()
            base[20] = base[20].format(self.master_ip)
            base[26] = base[26].format("worker" + str(idx+1), str(idx+1), len(self.dlist)+1)
            base = "".join(base)

            try:
                f = open(f"worker_node_{idx}.py", "w")
                f.write(base)
                f.close()
            except IOError:
                print("Worker code generation failed!")

        except FileNotFoundError:
            print("worker base code file not found")

    def shards_throughput(self, breakpoints: list) -> None:
        base = []
        with open("stage_base.py", 'r') as f:
            base = f.readlines()
            f.close()

        assert len(base) > 0, "Read shard base file failed"

        shard0_code = []
        with open("stage_shard0_throughput_base.py", 'r') as f:
            shard0_code = f.readlines()
            f.close()
        
        assert len(shard0_code) > 0, "Read shard0's base code file failed"

        shardn_code = []
        with open("stage_shardn_base.py", 'r') as f:
            shardn_code = f.readlines()
            f.close()
        
        assert len(shardn_code) > 0, "Read shard_i's base code file failed"

        shard_o_code = []
        with open("stage_shard_output_base.py", 'r') as f:
            shard_o_code = f.readlines()
            f.close()
        
        assert len(shard_o_code) > 0, "Read shard_output's base code file failed"

        base = "".join(base)

        for i in range(len(breakpoints) - 1):
            if i > 0:
                scode_list = shardn_code.copy()
                scode_list[6] = scode_list[6].format(i)
                scode_list[8] = scode_list[8].format(i)
                scode_list[15] = scode_list[15].format(breakpoints[i+1] - breakpoints[i])
                scode_list[40] = scode_list[40].format(breakpoints[i] - 2, breakpoints[i+1] - 1)
                scode_list[41] = scode_list[41].format(breakpoints[i] - 1)
                base += "".join(scode_list)
            else:
                shard0_code[15] = shard0_code[15].format(breakpoints[i+1] - breakpoints[i] - 1)
                base += "".join(shard0_code)

        shard_o_code[3] = shard_o_code[3].format(len(breakpoints) - 1)
        shard_o_code[6] = shard_o_code[6].format(len(breakpoints) - 1)
        base += "".join(shard_o_code)

        try:
            f = open("stages.py", "w")
            f.write(base)
            f.close()
        except IOError:
            print("Master code generation failed!")

    def shards_latency(self, breakpoints: list) -> None:
        base = []
        with open("stage_latency_base.py", 'r') as f:
            base = f.readlines()
            f.close()

        assert len(base) > 0, "Read shard base file failed"

        shard0_code = []
        with open("stage_shard0_latency_base.py", 'r') as f:
            shard0_code = f.readlines()
            f.close()
        
        assert len(shard0_code) > 0, "Read shard0's base code file failed"

        shardn_code = []
        with open("stage_shardn_latency_base.py", 'r') as f:
            shardn_code = f.readlines()
            f.close()
        
        assert len(shardn_code) > 0, "Read shard_i's base code file failed"

        shard_o_code = []
        with open("stage_shard_output_base.py", 'r') as f:
            shard_o_code = f.readlines()
            f.close()
        
        assert len(shard_o_code) > 0, "Read shard_output's base code file failed"

        base = "".join(base)

        ckpt_idx_dict = {}

        for i in range(len(breakpoints) - 1):
            if self.dlist[i] not in ckpt_idx_dict:
                ckpt_idx_dict[self.dlist[i]] = 0
            else:
                ckpt_idx_dict[self.dlist[i]] = ckpt_idx_dict[self.dlist[i]] + 1
            
            if i > 0:
                scode_list = shardn_code.copy()
                scode_list[6] = scode_list[6].format(i)
                scode_list[8] = scode_list[8].format(i)
                scode_list[15] = scode_list[15].format(breakpoints[i+1] - breakpoints[i])
                scode_list[29] = scode_list[29].format(ckpt_idx_dict[self.dlist[i]])
                scode_list[40] = scode_list[40].format(breakpoints[i] - 2, breakpoints[i+1] - 1)
                scode_list[41] = scode_list[41].format(breakpoints[i] - 1)
                base += "".join(scode_list)
            else:
                shard0_code[15] = shard0_code[15].format(breakpoints[i+1] - breakpoints[i] - 1)
                base += "".join(shard0_code)

        if self.dlist[-1] not in ckpt_idx_dict:
            ckpt_idx_dict[self.dlist[-1]] = 0
        else:
            ckpt_idx_dict[self.dlist[-1]] = ckpt_idx_dict[self.dlist[-1]] + 1

        shard_o_code[3] = shard_o_code[3].format(len(breakpoints) - 1)
        shard_o_code[6] = shard_o_code[6].format(len(breakpoints) - 1)
        shard_o_code[21] = shard_o_code[21].format(ckpt_idx_dict[self.dlist[-1]])
        base += "".join(shard_o_code)

        try:
            f = open("stages.py", "w")
            f.write(base)
            f.close()
        except IOError:
            print("Master code generation failed!")

class RemoteExecutor:
    """ Use pdsh to execute commands on remote master and workers"""
    def __init__(self, breakpoints: list, distribution_list: list) -> None:
        self.breakpoints = breakpoints
        self.distribution_list = distribution_list

    def execute_master(self):
        hostname = "192.168.1." + self.distribution_list[0]
        username = username_mapping(self.distribution_list[0])
        # use ssh rcmd module to avoid rcmd (rsh) permission/socket errors
        command = f"pdsh -R ssh -w {username}@{hostname} 'cd /home/{username}/llama/llama-distributed-inference && python3 master_node.py'"
        os.system(command)

    def execute_workers(self):
        for i in range(1, len(self.distribution_list)):
            hostname = "192.168.1." + self.distribution_list[i]
            username = username_mapping(self.distribution_list[i])
            # use ssh rcmd module to avoid rcmd (rsh) permission/socket errors
            command = f"pdsh -R ssh -w {username}@{hostname} 'cd /home/{username}/llama/llama-distributed-inference && python3 worker_node_{i}.py'"
            os.system(command)

    def _run_ssh_and_capture(self, hostname: str, username: str, remote_cmd: str, logfile_local: str):
        """Run ssh command to remote host, stream output to local console (prefixed by host) and write a local log file under ./logs/.

        Uses subprocess.Popen so output is printed live to the controller while also saved.
        """
        full_target = f"{username}@{hostname}"
        start_ts = datetime.datetime.now().isoformat()

        logs_dir = Path("logs")
        try:
            logs_dir.mkdir(exist_ok=True)
        except Exception:
            pass

        logpath = logs_dir / logfile_local
        chars_out = 0
        chars_err = 0

        with open(logpath, "w", buffering=1) as f:
            f.write(f"--- START {start_ts} ---\n")
            f.write(f"$ ssh {full_target} '{remote_cmd}'\n\n")
            f.flush()

            try:
                # merge stderr into stdout so we get a single ordered stream
                proc = subprocess.Popen(["ssh", full_target, remote_cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
            except Exception as e:
                errmsg = str(e) + "\n"
                f.write("--- ERROR START ---\n")
                f.write(errmsg)
                f.write("--- ERROR END ---\n")
                f.write(f"--- RETURN CODE: -1 ---\n")
                f.write(f"--- END {datetime.datetime.now().isoformat()} ---\n")
                return {"host": hostname, "ret": -1, "out_len": 0, "err_len": len(errmsg), "log": str(logpath)}

            # read line by line and stream to console + log
            try:
                if proc.stdout is not None:
                    for raw_line in proc.stdout:
                        if raw_line is None:
                            break
                        line = raw_line
                        # write to local log
                        f.write(line)
                        f.flush()
                        chars_out += len(line)
                        # print to controller console with host prefix
                        print(f"{hostname}: {line}", end="", flush=True)

                proc.wait()
                ret = proc.returncode
            except Exception as e:
                # if streaming read failed
                errstr = str(e) + "\n"
                f.write("--- STREAM ERROR ---\n")
                f.write(errstr)
                f.write("--- END STREAM ERROR ---\n")
                f.write(f"--- RETURN CODE: -1 ---\n")
                f.write(f"--- END {datetime.datetime.now().isoformat()} ---\n")
                return {"host": hostname, "ret": -1, "out_len": chars_out, "err_len": len(errstr), "log": str(logpath)}

            # final footer in log
            f.write(f"\n--- RETURN CODE: {ret} ---\n")
            f.write(f"--- END {datetime.datetime.now().isoformat()} ---\n")

        return {"host": hostname, "ret": ret, "out_len": chars_out, "err_len": chars_err, "log": str(logpath)}

    def execute_parallel(self, wait: bool = True):
        """Execute master and all workers in parallel via SSH, capture logs locally under ./logs/ and return summary.

        This does not rely on pdsh; it uses concurrent.futures + ssh subprocess for per-host control.
        """
        tasks = []
        results = []
        max_workers = max(1, len(self.distribution_list))
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
            # master
            master_host = "192.168.1." + self.distribution_list[0]
            master_user = username_mapping(self.distribution_list[0])
            master_cmd = f"cd /home/{master_user}/llama/llama-distributed-inference && python3 master_node.py"
            master_log = f"master_{self.distribution_list[0]}.log"
            tasks.append(ex.submit(self._run_ssh_and_capture, master_host, master_user, master_cmd, master_log))
            time.sleep(3)  # stagger master start a bit before

            # workers
            for i in range(0, len(self.distribution_list)):
                host = "192.168.1." + self.distribution_list[i]
                user = username_mapping(self.distribution_list[i])
                if int(self.distribution_list[i]) in (119, 121):
                    cmd = f"cd /home/{user}/llama/llama-distributed-inference && /home/{user}/anaconda3/envs/llama2/bin/python3 worker_node_{i}.py"
                else:
                    cmd = f"cd /home/{user}/llama/llama-distributed-inference && python3 worker_node_{i}.py"
                print(f"Executing on {host}: {cmd}")
                log = f"worker_{i}_{self.distribution_list[i]}.log"
                tasks.append(ex.submit(self._run_ssh_and_capture, host, user, cmd, log))

            if wait:
                for fut in concurrent.futures.as_completed(tasks):
                    try:
                        r = fut.result()
                        results.append(r)
                        print(f"{r['host']}: return {r['ret']}, stdout bytes {r['out_len']}, stderr bytes {r['err_len']}, log={r['log']}")
                    except Exception as e:
                        print(f"task failed: {e}")
        return results

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', '-m', default='7b', type=str, choices=['7b', '13b'],
                        help="Choose model size for partitioning")
    parser.add_argument('--partition', '-p', action='store_true',
                        help="Enable model partitioning")
    parser.add_argument('--codegen', '-c', action='store_true',
                        help="Enable code generation")
    parser.add_argument('--deploy', '-d', action='store_true',
                        help="Enable model and code deployment to remote nodes")
    args = parser.parse_args()
    # for breakpoints list [a, b, c, d]
    # the partitioner will partition the model to: [a, b), [b, c), [c, d), norm+output
    breakpoints = [0, 1, 32, 33]

    # the element of distribution list must match the partitioned shards
    distribution_list = ["137", "135", "137", "137"]

    # It's better to store the master's ssh public key on workers' ~/.ssh/authorized_keys,
    # (include the master's device itself if a worker is assigned to the same device)
    # to avoid password input during scp transmission

    # Noted that: all templates are based on edge device's ubuntu environment.
    # the generated codes may be manually modified for correct functioning,
    # e.g. the name of network interface

    copier = SCPCopier(".", distribution_list)
    if args.partition:
        if args.model == '13b':
            partitioner = LLaMAPartitioner13B(breakpoints)
            partitioner.execute_all()
        else:
            partitioner = LLaMAPartitioner7B(breakpoints)
            partitioner.partition() 

        copier.copy_model()


    if args.codegen:
        code_gen = CodeGenerator(distribution_list, "192.168.1." + distribution_list[0])
        code_gen.master_latency()
        code_gen.shards_latency(breakpoints)
        copier.copy_stage()
        copier.copy_master()
        copier.copy_worker(code_gen)
        os.system("rm shard*")
        os.system("rm master_node.py")
        os.system("rm worker_node_*.py")

    if args.deploy:
        executor = RemoteExecutor(breakpoints, distribution_list)
        # run master and workers in parallel and capture logs locally under ./logs/
        executor.execute_parallel(wait=True)
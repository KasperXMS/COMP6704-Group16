import torch
from pathlib import Path
import os

def username_mapping(code: str):
    if int(code) == 114:
        return "zmj"
    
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
            filename = f"worker_node.py"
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


    def test(self):
        with open("master_throughput_base.py", "r") as f:
            base = f.readlines()
            f.close()
            for i, line in enumerate(base):
                if line.find("{}") > -1:
                    print(i)

    def master_throughput(self, micro_batch_size: int = 4) -> None:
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

            forwarding_rrefs = "out0_rref = self.p1_rref.remote().forward(x_rref, start_pos, mini_idx)\n"
            for i in range(1, (len(self.dlist)) - 1):
                forwarding_rrefs += f"\t\t\t\tout{i}_rref = self.p{i+1}_rref.remote().forward(out{i-1}_rref, start_pos, mini_idx)\n"

            forwarding_rrefs += f"\t\t\t\tout.append(self.p{len(self.dlist)}_rref.rpc_async().forward(out{len(self.dlist) - 2}_rref))\n"

            base[32] = base[32].format('"' + self.master_ip + '"')
            base[43] = base[43].format(model_rrefs)
            base[51] = base[51].format(forwarding_rrefs)
            base[170] = base[170].format(len(self.worker_dict) + 1)
            base[201] = base[201].format(micro_batch_size)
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
                model_rrefs += f"self.p{i}_rref = rpc.remote(\"{self.worker_dict[self.dlist[i-1]]}\", stages.Shard{i-1}, args=(args,))\n"

            forwarding_rrefs = "out0_rref = self.p1_rref.remote().forward(tokens.cpu(), start_pos)\n"
            for i in range(1, (len(self.dlist)) - 1):
                forwarding_rrefs += f"\t\t\tout{i}_rref = self.p{i+1}_rref.remote().forward(out{i-1}_rref, start_pos)\n"

            forwarding_rrefs += f"\t\t\tout = self.p{len(self.dlist)}_rref.rpc_sync().forward(out{len(self.dlist) - 2}_rref)\n"

            base[30] = base[30].format('"' + self.master_ip + '"')
            base[41] = base[41].format(model_rrefs)
            base[45] = base[45].format(forwarding_rrefs)
            base[162] = base[162].format(len(self.worker_dict) + 1)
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
            base[26] = base[26].format(self.worker_dict[self.dlist[idx]], self.worker_dict[self.dlist[idx]].split('r')[-1], len(self.worker_dict) + 1)
            base = "".join(base)

            try:
                f = open("worker_node.py", "w")
                f.write(base)
                f.close()
            except IOError:
                print("Worker code generation failed!")

        except FileNotFoundError:
            print("worker base code file not found")

    def shards_throughput(self, breakpoints: list) -> None:
        base = []
        with open("stage_throughput_base.py", 'r') as f:
            base = f.readlines()
            f.close()

        assert len(base) > 0, "Read shard base file failed"

        shard0_code = []
        with open("stage_shard0_throughput_base.py", 'r') as f:
            shard0_code = f.readlines()
            f.close()
        
        assert len(shard0_code) > 0, "Read shard0's base code file failed"

        shardn_code = []
        with open("stage_shardn_throughput_base.py", 'r') as f:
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

    def shards_latency(self, breakpoints: list) -> None:
        base = []
        with open("stage_base.py", 'r') as f:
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



if __name__ == '__main__':
    # for breakpoints list [a, b, c, d]
    # the partitioner will partition the model to: [a, b), [b, c), [c, d), norm+output
    breakpoints = [0, 10, 20, 30, 41]
    
    partitioner = LLaMAPartitioner13B(breakpoints)
    # partitioner.partition()
    partitioner.concatenate()

    # the element of distribution list must match the partitioned shards
    distribution_list = ["126", "119", "116", "107", "107"]

    # It's better to store the master's ssh public key on workers' ~/.ssh/authorized_keys,
    # (include the master's device itself if a worker is assigned to the same device)
    # to avoid password input during scp transmission

    # Noted that: all templates are based on edge device's ubuntu environment.
    # the generated codes may be manually modified for correct functioning,
    # e.g. the name of network interface

    copier = SCPCopier(".", distribution_list)
    copier.copy_model()
    code_gen = CodeGenerator(distribution_list, "192.168.1." + distribution_list[0])
    code_gen.master_throughput()
    code_gen.shards_throughput(breakpoints)
    copier.copy_stage()
    copier.copy_master()
    copier.copy_worker(code_gen)
    os.system("rm shard*")
    os.system("rm master_node.py")
    os.system("rm worker_node.py")




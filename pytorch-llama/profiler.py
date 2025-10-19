import torch
import torch.nn as nn
import collections
import time

## usage:
#  encapsule the model you want to profile, lke this:
#
#  model = LLaMA(args)
#  model = Profiler(model)
#
#  then use it like a normal nn.Module
## NOTE: 1. The order of submodules defined in a module's __init__()
##          MUST BE MATCHED to that order in forward().
##       2. To enable backward profiling, NO INPLACE METHOD shall be 
##          used in forward().


class Profiler(nn.Module):
    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model
        self.forward_time = []
        self.backward_time = []
        self.queue = collections.deque([])
        self.layer_dict = collections.OrderedDict()
        self.i = 0
        self.init_time = -1
        self.ttl_infer_time = 0.0

        layer_idx = 0
        print("Profiling layers...")
        total_params = 0
        trainable_params = 0
        print(f"layer_id\tlayer_name\tparams\ttrainable")
        for name, module in self.model.named_children():
            self.queue.append((name, module))
            while len(self.queue) > 0:
                node = self.queue.popleft()
                flag = True
                new_queue = []

                ## The below conditional statement is added for
                ## profiling the LLaMA-2 model on encoder-layer granularity.
                ## remove the 'if' statement for maximum granularity.
                if not node[0].split('.')[-1].isdigit():

                    for n, mod in node[1].named_children():
                        flag = False
                        new_queue.append((node[0] + "." + n, mod))
                    
                if flag:
                    self.layer_dict[node[0]] = 0.0
                    # remove inplace property of ReLU module
                    if isinstance(node[1], nn.ReLU):
                        node[1].__init__(inplace=False)
                    layer_idx += 1
                    params = 0
                    required_grad = False
                    for param_name, param in node[1].named_parameters():

                        # parameter size profile
                        print(node[0], ".", param_name, " - ", param.size())
                        if 'weight' in param_name:
                            params += torch.prod(torch.LongTensor(list(param.size())))
                            if param.requires_grad:
                                required_grad = True
                        elif 'bias' in param_name:
                            params += torch.prod(torch.LongTensor(list(param.size())))

                    if required_grad:
                        trainable_params += params

                    total_params += params

                    print(f"{layer_idx}\t{node[0]}\t{params}\t{required_grad}")

                    # time profile, uncomment the last two line for backward time profiling
                    node[1].register_forward_pre_hook(self.layer_forward_time_start)
                    node[1].register_forward_hook(self.layer_forward_time_end)
                    # node[1].register_full_backward_pre_hook(self.layer_backward_time_start)
                    # node[1].register_full_backward_hook(self.layer_backward_time_end)

                else:
                    new_queue.reverse()
                    self.queue.extendleft(new_queue)
        
        print(f"Total params: {total_params} - Trainable params: {trainable_params}")

        model.register_forward_pre_hook(self.model_forward_pre_hook)
        model.register_forward_hook(self.model_forward_hook)


    def layer_forward_time_start(self, layer, input):
        torch.cuda.synchronize()
        self.forward_time.append(time.time())

    def layer_forward_time_end(self, layer: nn.Module, input, output):
        torch.cuda.synchronize()
        self.forward_time.append(time.time())
        layer_name = list(self.layer_dict.keys())[self.i]
        self.layer_dict[layer_name] = (self.forward_time[-1] - self.forward_time[-2]) * 1000
        self.i += 1
        if self.i >= len(self.layer_dict):
            self.i = 0

    def layer_backward_time_start(self, layer, input):
        torch.cuda.synchronize()
        self.backward_time.append(time.time())

    def layer_backward_time_end(self, layer, input, output):
        torch.cuda.synchronize()
        self.backward_time.append(time.time())
        print(f"Layer: {layer} - backward time: {(self.backward_time[-1] - self.backward_time[-2]) * 1000} ms")

    def model_forward_pre_hook(self, module, input):
        torch.cuda.synchronize()
        self.init_time = time.time()

    def model_forward_hook(self, module, input, output): 
        for layer in self.layer_dict.keys():
            fw_time = self.layer_dict[layer]
            if fw_time < 1000:
                print(f"Layer {layer} - forward time: {fw_time} ms")
                pass
            else:
                print(f"Layer {layer} - forward time: {fw_time / 1000} s")
                pass


    def forward(self, tokens: torch.Tensor, *args):
        output = self.model(tokens, *args)
        return output
    
if __name__ == '__main__':
    from torchvision.models import resnet18
    model = resnet18(num_classes=1000)
    model = Profiler(model)

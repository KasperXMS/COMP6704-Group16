# shard_idx
# shard_idx
# layer_num
# start_point, end_point
# start_point + 1

class Shard{}(nn.Module):
    def __init__(self, args: ModelArgs):
        super(Shard{}, self).__init__()

        assert args.vocab_size != -1, "Vocab size must be set"

        self.args = args

        self.layers = nn.ModuleList()
        for layer_id in range({}):
            self.layers.append(EncoderBlock(args).to(self.args.device))
        # self.layers.to(self.args.device)

        self.freqs_complex = precompute_theta_pos_frequencies(self.args.dim // self.args.n_heads, self.args.max_seq_len * 2, device=self.args.device)
        
        self._initialize_weights()

    def _initialize_weights(self):
        # load pretrained weights
        prev_time = time.time()
        
        checkpoints = sorted(Path(self.args.checkpoints_dir).glob("*.pth"))
        assert len(checkpoints) > 0, f"no checkpoint files found in {checkpoints_dir}"
        ckpt_path = checkpoints[{}]
        print(f'Loading checkpoint "{ckpt_path}"')
        checkpoint = torch.load(ckpt_path, map_location="cpu")
        print(f"Loaded checkpoint in {time.time() - prev_time:.6f}s")
        prev_time = time.time()

        # del checkpoint['rope.freqs']
        new_state_dict = OrderedDict()
        for k,v in checkpoint.items():
            if 'layers' in k:
                names_list = k.split('.')
                if {} < int(names_list[1]) < {}:
                    names_list[1] = str(int(names_list[1]) - {})
                name = '.'.join(names_list)
                new_state_dict[name] = v 

        # print(new_state_dict.keys())

        self.load_state_dict(new_state_dict, strict=True)
        print(f"Loaded state dict in {time.time() - prev_time:.2f}s")
        

    def forward(self, rref_h, start_pos: int, mini_idx: int):
        h = rref_h.to_here()
        torch.cuda.synchronize()
        start_time = time.time()
        # (B, Seq_Len)
        seq_len = 1
        assert seq_len == 1, "Only one token at a time can be processed"

        # Retrieve the pairs (m, theta) corresponding to the positions [start_pos, start_pos + seq_len]
        freqs_complex = self.freqs_complex[start_pos:start_pos + seq_len]
        
        # Consecutively apply all the encoder layers
        with torch.no_grad():
            for layer in self.layers:
                h = layer(h.cuda(), start_pos, mini_idx, freqs_complex)

        torch.cuda.synchronize()
        print("time: ", (time.time() - start_time) * 1000)
        return h.cpu()
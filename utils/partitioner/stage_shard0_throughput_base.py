# layer_num

class Shard0(nn.Module):
    def __init__(self, args: ModelArgs):
        super(Shard0, self).__init__()

        assert args.vocab_size != -1, "Vocab size must be set"

        self.args = args
        # print(self.args.device)
        self.vocab_size = args.vocab_size
        self.n_layers = args.n_layers
        self.tok_embeddings = nn.Embedding(self.vocab_size, args.dim).to(self.args.device)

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
        ckpt_path = checkpoints[0]
        print(f'Loading checkpoint "{ckpt_path}"')
        checkpoint = torch.load(ckpt_path, map_location="cpu")
        print(f"Loaded checkpoint in {time.time() - prev_time:.6f}s")
        prev_time = time.time()

        # print(new_state_dict.keys())

        self.load_state_dict(checkpoint, strict=True)
        print(f"Loaded state dict in {time.time() - prev_time:.2f}s")
    
    def forward(self, rref_h, start_pos: int, mini_idx: int):
        tokens = rref_h.to_here()
        torch.cuda.synchronize()
        start_time = time.time()
        # (B, Seq_Len)
        batch_size, seq_len = tokens.shape
        assert seq_len == 1, "Only one token at a time can be processed"

        # (B, Seq_Len) -> (B, Seq_Len, Dim)
        h = self.tok_embeddings(tokens.cuda())

        # Retrieve the pairs (m, theta) corresponding to the positions [start_pos, start_pos + seq_len]
        freqs_complex = self.freqs_complex[start_pos:start_pos + seq_len]
        
        # Consecutively apply all the encoder layers
        for layer in self.layers:
            h = layer(h, start_pos, mini_idx, freqs_complex)

        torch.cuda.synchronize()
        print("time: ", (time.time() - start_time) * 1000)
        
        return h.cpu()
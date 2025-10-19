# shard_idx
# shard_idx

class Shard{}(nn.Module):

    def __init__(self, args: ModelArgs):
        super(Shard{}, self).__init__()

        self.args = args

        self.vocab_size = args.vocab_size
        self.norm = RMSNorm(args.dim, eps=args.norm_eps).to(args.device)
        self.output = nn.Linear(args.dim, self.vocab_size, bias=False).to(args.device)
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

        self.load_state_dict(checkpoint, strict=True)
        print(f"Loaded state dict in {time.time() - prev_time:.2f}s")


    def forward(self, rref_h):
        h = rref_h.to_here()
        torch.cuda.synchronize()
        start_time = time.time()
        
        h = self.norm(h.cuda())
        output = self.output(h).float()
        torch.cuda.synchronize()
        print("time: ", (time.time() - start_time) * 1000)
        return output.cpu()
from typing import Optional, List
import torch
import time
from pathlib import Path
import json
from sentencepiece import SentencePieceProcessor
from tqdm import tqdm

from model import ModelArgs, Transformer

class LLaMA:

    def __init__(self, model: Transformer, tokenizer: SentencePieceProcessor, model_args: ModelArgs):
        self.model = model
        self.tokenizer = tokenizer
        self.args = model_args

    @staticmethod
    def build(checkpoints_dir: str, tokenizer_path: str, load_model: bool, max_seq_len: int, max_batch_size: int, device: str):
        prev_time = time.time()
        if load_model:
            checkpoints = sorted(Path(checkpoints_dir).glob("*.pth"))
            assert len(checkpoints) > 0, f"no checkpoint files found in {checkpoints_dir}"
            ckpt_path = checkpoints[0]
            print(f'Loading checkpoint "{ckpt_path}"')
            checkpoint = torch.load(ckpt_path, map_location="cpu")
            print(f"Loaded checkpoint in {time.time() - prev_time:.2f}s")
            prev_time = time.time()
        with open(Path(checkpoints_dir) / "params.json", "r") as f:
            params = json.loads(f.read())
        
        model_args: ModelArgs = ModelArgs(
            max_seq_len=max_seq_len,
            max_batch_size=max_batch_size,
            device=device,
            **params
        )

        tokenizer = SentencePieceProcessor()
        tokenizer.load(tokenizer_path)
        model_args.vocab_size = tokenizer.vocab_size()

        if device == "cuda":
            torch.set_default_tensor_type(torch.cuda.HalfTensor)
        else:
            torch.set_default_tensor_type(torch.BFloat16Tensor)
        
        model = Transformer(model_args).to(device)

        

        if load_model:
            # The only unmatched key in the checkpoint is rope.freqs. Remove it
            del checkpoint['rope.freqs']
            model.load_state_dict(checkpoint, strict=True)
            print(f"Loaded state dict in {time.time() - prev_time:.2f}s")
        
        return LLaMA(model, tokenizer, model_args)

    def text_completion(self, prompts: List[str], temperature: float = 0.6, top_p: float = 0.9, max_gen_len: Optional[int] = None):
        if max_gen_len is None:
            max_gen_len = self.args.max_seq_len - 1
        # Convert each prompt into tokens
        prompt_tokens = [self.tokenizer.encode(prompt, out_type=int, add_bos=True, add_eos=False)[:32] for prompt in prompts]
        # Make sure the batch size is not too large
        batch_size = len(prompt_tokens)
        assert batch_size <= self.args.max_batch_size, f"batch size must be less than or equal to {self.args.max_batch_size}"
        min_prompt_len = min(len(prompt) for prompt in prompt_tokens)
        max_prompt_len = max(len(prompt) for prompt in prompt_tokens)
        # Make sure the prompt length is not larger than the maximum sequence length
        assert max_prompt_len <= self.args.max_seq_len, f"prompt length must be less than or equal to {self.args.max_seq_len}"
        total_len = min(self.args.max_seq_len, max_gen_len + max_prompt_len)

        # Create the list that will contain the generated tokens, along with the initial prompt tokens
        pad_id = self.tokenizer.pad_id()
        tokens = torch.full((batch_size, total_len), pad_id, dtype=torch.long, device=device)
        for k, t in enumerate(prompt_tokens):
            # Populate the initial tokens with the prompt tokens
            tokens[k, : len(t)] = torch.tensor(t, dtype=torch.long, device=device)
        
        eos_reached = torch.tensor([False] * batch_size, device=device)
        prompt_tokens_mask = tokens != pad_id # True if the token is a prompt token, False otherwise
        cur_iterator = tqdm(range(min_prompt_len, total_len), desc="Generating tokens")
        prev_pos = 0
        for cur_pos in cur_iterator:
            with torch.no_grad():
                torch.cuda.synchronize()
                start_time = time.time()
                logits = self.model.forward(tokens[:, prev_pos:cur_pos], prev_pos)
                torch.cuda.synchronize()
                print("time: ", (time.time() - start_time) * 1000)
            if temperature > 0:
                # The temperature is applied before the softmax
                probs = torch.softmax(logits[:, -1] / temperature, dim=-1)
                next_token = self._sample_top_p(probs, top_p)
            else:
                # Greedily select the token with the max probability
                next_token = torch.argmax(logits[:, -1], dim=-1)

            next_token = next_token.reshape(-1) #Mingjin -- next token is generated
            # Only replace token if it is a padding token
            next_token = torch.where(prompt_tokens_mask[:, cur_pos], tokens[:, cur_pos], next_token)
            tokens[:, cur_pos] = next_token
            # EOS is reached only if we found an EOS token for a padding position
            eos_reached |= (~prompt_tokens_mask[:, cur_pos]) & (next_token == self.tokenizer.eos_id)
            prev_pos = cur_pos
            if all(eos_reached):
                break

        out_tokens = []
        out_text = []
        for prompt_index, current_prompt_tokens in enumerate(tokens.tolist()):
            # Cut to the EOS token, if present
            if self.tokenizer.eos_id in current_prompt_tokens:
                eos_idx = current_prompt_tokens.index(self.tokenizer.eos_id)
                current_prompt_tokens = current_prompt_tokens[:eos_idx]
            out_tokens.append(current_prompt_tokens)
            out_text.append(self.tokenizer.decode(current_prompt_tokens))
        return (out_tokens, out_text)
    
    def _sample_top_p(self, probs, p):
        # (B, vocab_size)
        probs_sort, probs_idx = torch.sort(probs, dim=-1, descending=True)
        # (B, vocab_size)
        probs_sum = torch.cumsum(probs_sort, dim=-1)
        # (B, vocab_size)
        # (Substracting "probs_sort" shifts the cumulative sum by 1 position to the right before masking)
        mask = probs_sum - probs_sort > p 
        # Zero out all the probabilities of tokens that are not selected by the Top P
        probs_sort[mask] = 0.0 
        # Redistribute the probabilities so that they sum up to 1.
        probs_sort.div_(probs_sort.sum(dim=-1, keepdim=True))
        # Sample a token (its index) from the top p distribution
        next_token = torch.multinomial(probs_sort, num_samples=1)
        # Get the token position in the vocabulary corresponding to the sampled index
        next_token = torch.gather(probs_idx, -1, next_token) 
        return next_token



if __name__ == '__main__':
    torch.manual_seed(0)

    allow_cuda = True
    device = 'cuda' if torch.cuda.is_available() and allow_cuda else 'cpu'

    prompts = [
        '''Tropical Storm <unk> formed as a tropical wave that emerged off the west coast of Africa near the end of August 2008 . It tracked south of Cape Verde and slowly developed , and on September 2 the disturbance became Tropical Depression Ten while located south @-@ southeast of the Cape Verde islands . As the depression became more organized , an eye @-@ like feature developed in the upper levels of the system . The depression was upgraded to Tropical Storm <unk> six hours after forming . <unk> was located in an area which was supportive for rapid intensification but was not forecast to intensify quickly . 
 <unk> continued to intensify throughout the afternoon as the storm became more symmetrical . However , due to the location of the storm , there was a lack of accurate wind speed readings , and the National Hurricane Center was uncertain of its actual intensity . Despite the lack of wind shear around the storm , the center became slightly exposed and ceased further intensification . The storm was also heading into an area where shear was <unk> to significantly increase due to an upper @-@ level trough diving southward . Despite convection being partially removed from the center of <unk> , the storm intensified slightly in the early morning hours on September 3 as thunderstorm activity to the south of the center became more organized . The intensification was forecast to be short in duration as the trough to the north was deepening , causing the wind shear to the west to become stronger . 
 <unk> reached its peak intensity of 65 mph ( 100 km / h ) around 8 a.m. ( <unk> ) as it continued to become more organized . However , there were indications that it had already begun to weaken . <unk> towards the north was becoming restricted and arc clouds began emanating from the storm , a sign that dry air was entering the system . During the afternoon hours , the structure of <unk> began to rapidly deteriorate as strong wind shear and dry air took their toll . By the late night , the center was almost completely exposed and only a band of convection persisted near the center . 
 Despite continuing effects from the strong wind shear , a large , deep burst of convection formed in the northern <unk> of <unk> . The center was found to have shifted towards the new convection leading to an increase in intensity . The forecast showed a slight decrease in wind shear as <unk> continued westward and no change in intensity over the 5 @-@ day forecast was predicted . However , the convection decreased once more and the low became completely exposed by the late morning hours and <unk> weakened again . By the afternoon , the center of <unk> was only a <unk> of clouds , devoid of convection . During the overnight hours on September 4 into the morning of September 5 , convection associated with <unk> began to <unk> somewhat , mostly to the north of the circulation , due to the strong <unk> wind shear . By mid @-@ morning , <unk> re @-@ intensified slightly due to the redevelopment of some convection . However , the redevelopment was short lived and wind shear again took its toll on <unk> by late morning . The convection around the system became <unk> from the center and <unk> weakened slightly . 
 The weakening trend continued through the afternoon as the storm was being affected by strong <unk> shear . <unk> became almost fully devoid of any convection by mid @-@ afternoon and the storm weakened to 40 mph ( 65 km / h ) , barely holding on to tropical storm status . <unk> regained a small amount of convection in the late night hours , but not enough to still be classified a tropical storm . Due to the lack of convection , <unk> was downgraded to a Tropical Depression at <unk> ( <unk> ) with winds of 35 mph ( 55 km / h ) . Since there was no convection around the system , it would have normally been classified a remnant low but , due to the possibility of the storm <unk> over the next several days , it was considered a tropical depression . The next morning , <unk> was downgraded to a remnant low as strong wind shear and dry air caused the demise of the storm . No redevelopment was expected with <unk> as it began to move over colder waters and remain under strong wind shear until it dissipated . 
 However , the remnant low associated with <unk> began to show signs of redevelopment during the afternoon on September 7 . <unk> around the system increased significantly and the low was no longer exposed . On September 8 , wind shear took over the system again . <unk> around the remnant low was torn away and the low was exposed once more . The National Hurricane Center did not state the chance of regeneration once the low became exposed . Finally , on September 9 , wind shear and dry air led to the remnants of <unk> deteriorating into an open wave . However , on September 10 , the remnants of <unk> redeveloped and global models picked up on the reformed system . Once more , the chance of regeneration was possible as the remnants of <unk> headed towards the Bahamas . However , on September 14 , dry air and wind shear caused the remnants to dissipate entirely .''',
    ]

    model = LLaMA.build(
        checkpoints_dir='../llama-2-7b-chat/',
        tokenizer_path='../tokenizer.model',
        load_model=True,
        max_seq_len=1024,
        max_batch_size=len(prompts),
        device=device
    )

    out_tokens, out_texts = (model.text_completion(prompts, max_gen_len=64))
    assert len(out_texts) == len(prompts)
    for i in range(len(out_texts)):
        print(f'{out_texts[i]}')
        print('-' * 50)


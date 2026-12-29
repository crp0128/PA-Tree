import random
import torch

def begin(seed, length, device):
    global uniforms, prompt_length
    rng = random.Random(seed)
    draws = [(rng.getrandbits(23) + .5) / 2**23 for _ in range(2064)]
    uniforms = torch.tensor(draws, dtype=torch.float32, device=device)
    prompt_length = length

def sample(logits, index):
    cdf = logits.float().softmax(-1).cumsum(-1)
    threshold = uniforms[index].reshape(-1,1) * cdf[:,-1:]
    return (cdf <= threshold).sum(-1).clamp_max(logits.shape[-1]-1)

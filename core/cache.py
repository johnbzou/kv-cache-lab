import torch

class KVCache:
    def __init__(self, config):
        H = config.n_head # number of heads
        A = config.n_embd // config.n_head # dimension per head
        # B: requests running together in one pass (1 for now, we generate one text at a time)
        # M: tokens remembered so far

        # KEYS and VALUES come from fixed learned weights during generation (K = W_k @ x, x = this block's input)
        # the current token's query is compared with the KEYS, and the scores decide how much of each VALUE it takes
        # SHAPE: B x H x M x A for each block
        self.keys : list[torch.Tensor] = [torch.zeros(1, H, 0, A)] * config.n_layer
        self.values : list[torch.Tensor] = [torch.zeros(1, H, 0, A)] * config.n_layer
        
          
    def update(self, layer, keys: torch.Tensor, values: torch.Tensor):
        self.keys[layer] = torch.cat([self.keys[layer], keys], dim=2) # extend the M
        self.values[layer] = torch.cat([self.values[layer], values], dim=2) # extend the M
        return self.keys[layer], self.values[layer]
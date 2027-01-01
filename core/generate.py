import torch

@torch.no_grad()
def generate(model, ids_BL, n_new):
    for n in range(n_new):
        logits_BLV = model(ids_BL)
        next_token_BV = logits_BLV[:, -1, :] # 
        best_token = next_token_BV.argmax(dim=-1, keepdim=True)
        ids_BL = torch.cat([ids_BL, best_token], dim=1)
    return ids_BL

if __name__ == "__main__":
    from core.gpt2.load import load_model, load_tokenizer

    model, tokenizer = load_model(), load_tokenizer()
    ids_BL = torch.tensor([tokenizer.encode("The cat sat on the").ids])
    out_BL = generate(model, ids_BL, n_new=20)
    print(tokenizer.decode(out_BL[0].tolist()))
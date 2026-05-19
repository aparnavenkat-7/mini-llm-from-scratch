# load the saved model and generate text
# usage: python generate.py "your prompt here"

import torch
import sys
from model import MiniLLM
from tokenizer import BPETokenizer
import re
from collections import defaultdict

def load_model(checkpoint_path='mini_llm.pt'):
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    cfg = checkpoint['config']

    # rebuild tokenizer
    tokenizer = BPETokenizer(vocab_size=cfg['vocab_size'])
    tokenizer.vocab = checkpoint['tokenizer_vocab']
    tokenizer.merges = checkpoint['tokenizer_merges']

    # rebuild model
    model = MiniLLM(
        vocab_size=cfg['vocab_size'],
        d_model=cfg['d_model'],
        n_heads=cfg['n_heads'],
        n_layers=cfg['n_layers'],
        d_ff=cfg['d_ff'],
        max_seq_len=cfg['max_seq_len'],
    )
    model.load_state_dict(checkpoint['model_state'])
    model.eval()
    return model, tokenizer

def generate(prompt, max_tokens=50, temperature=0.8, top_k=40):
    model, tokenizer = load_model()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = model.to(device)

    token_ids = tokenizer.encode(prompt)
    if not token_ids:
        print("couldn't encode prompt")
        return

    idx = torch.tensor([token_ids], dtype=torch.long).to(device)
    out = model.generate(idx, max_new_tokens=max_tokens,
                         temperature=temperature, top_k=top_k)
    result = tokenizer.decode(out[0].tolist())
    print(f"\nprompt: {prompt}")
    print(f"output: {result}\n")

if __name__ == '__main__':
    prompt = sys.argv[1] if len(sys.argv) > 1 else "the model learns"
    generate(prompt)

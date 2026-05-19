# training script - ties everything together
# run this and watch the loss go down :)

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from model import MiniLLM
from tokenizer import BPETokenizer
import time

# small dataset to train on - just so the model actually learns something
TRAINING_TEXT = """
the quick brown fox jumps over the lazy dog
learning machine learning is really fun and interesting
neural networks learn by adjusting weights through backpropagation
the transformer architecture changed everything in natural language processing
attention is all you need was a very important paper
language models predict the next word given the previous words
deep learning has many layers that transform the input data
the loss function measures how wrong the model is
gradient descent helps the model find better weights
training a language model requires a lot of text data
the model generates text by sampling from a probability distribution
tokenization breaks text into smaller pieces called tokens
embeddings convert tokens into dense vector representations
the feed forward network processes each token independently
residual connections help gradients flow through deep networks
layer normalization stabilizes training of deep neural networks
the vocabulary size determines how many unique tokens exist
a larger model has more parameters and can learn more complex patterns
overfitting happens when the model memorizes training data
dropout randomly zeros out activations to prevent overfitting
the learning rate controls how fast the model updates its weights
adam optimizer adapts the learning rate for each parameter
a batch is a small group of examples processed together
epochs are complete passes through the entire training dataset
the context window is the maximum number of tokens the model can see
""".strip()

class TextDataset(Dataset):
    def __init__(self, token_ids, seq_len):
        self.token_ids = token_ids
        self.seq_len = seq_len

    def __len__(self):
        return max(0, len(self.token_ids) - self.seq_len)

    def __getitem__(self, idx):
        chunk = self.token_ids[idx : idx + self.seq_len + 1]
        x = torch.tensor(chunk[:-1], dtype=torch.long)
        y = torch.tensor(chunk[1:],  dtype=torch.long)
        return x, y


def train():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"using device: {device}")

    # train tokenizer on our text
    tokenizer = BPETokenizer(vocab_size=500)
    tokenizer.train(TRAINING_TEXT)

    # encode the whole training text
    token_ids = tokenizer.encode(TRAINING_TEXT)
    print(f"total tokens: {len(token_ids)}")

    if len(token_ids) < 10:
        print("not enough tokens to train on!")
        return

    SEQ_LEN = min(32, len(token_ids) // 2)

    dataset = TextDataset(token_ids, SEQ_LEN)
    loader  = DataLoader(dataset, batch_size=4, shuffle=True, drop_last=True)

    # model config - small but functional
    model = MiniLLM(
        vocab_size=len(tokenizer.vocab),
        d_model=128,
        n_heads=4,
        n_layers=4,
        d_ff=512,
        max_seq_len=SEQ_LEN,
        dropout=0.1
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=3e-4,
        betas=(0.9, 0.95),
        weight_decay=0.1
    )

    # simple cosine LR schedule
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=200, eta_min=1e-5
    )

    print("\nstarting training...\n")
    EPOCHS = 50
    model.train()

    for epoch in range(EPOCHS):
        total_loss = 0
        batches = 0
        t0 = time.time()

        for x, y in loader:
            x, y = x.to(device), y.to(device)

            _, loss = model(x, targets=y)

            optimizer.zero_grad()
            loss.backward()

            # gradient clipping - prevents exploding gradients
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

            optimizer.step()
            scheduler.step()

            total_loss += loss.item()
            batches += 1

        avg_loss = total_loss / max(batches, 1)
        elapsed  = time.time() - t0

        if (epoch + 1) % 10 == 0:
            print(f"epoch {epoch+1:3d}/{EPOCHS} | loss: {avg_loss:.4f} | "
                  f"perplexity: {torch.exp(torch.tensor(avg_loss)).item():.2f} | "
                  f"time: {elapsed:.1f}s")

    # save model
    torch.save({
        'model_state': model.state_dict(),
        'tokenizer_vocab': tokenizer.vocab,
        'tokenizer_merges': tokenizer.merges,
        'config': {
            'vocab_size': len(tokenizer.vocab),
            'd_model': 128,
            'n_heads': 4,
            'n_layers': 4,
            'd_ff': 512,
            'max_seq_len': SEQ_LEN,
        }
    }, 'mini_llm.pt')
    print("\nmodel saved to mini_llm.pt")

    # quick generation test
    print("\n--- generation test ---")
    seed_text = "the model"
    seed_ids = tokenizer.encode(seed_text)
    if seed_ids:
        idx = torch.tensor([seed_ids], dtype=torch.long).to(device)
        out_ids = model.generate(idx, max_new_tokens=20, temperature=0.8)
        generated = tokenizer.decode(out_ids[0].tolist())
        print(f"prompt: '{seed_text}'")
        print(f"generated: '{generated}'")

if __name__ == '__main__':
    train()

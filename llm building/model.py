# the actual transformer model
# i tried to keep this clean and readable, comments explain each part

import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        assert d_model % n_heads == 0

        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads  # dimension per head

        # Q, K, V projections
        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)
        self.W_o = nn.Linear(d_model, d_model, bias=False)

        self.dropout = nn.Dropout(0.1)

    def split_heads(self, x):
        # x: (batch, seq_len, d_model) -> (batch, n_heads, seq_len, d_k)
        B, T, _ = x.shape
        x = x.view(B, T, self.n_heads, self.d_k)
        return x.transpose(1, 2)

    def forward(self, x, mask=None):
        B, T, _ = x.shape

        Q = self.split_heads(self.W_q(x))
        K = self.split_heads(self.W_k(x))
        V = self.split_heads(self.W_v(x))

        # attention scores: QK^T / sqrt(d_k)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)

        # causal mask - can't look at future tokens
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))

        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # weighted sum of values
        out = torch.matmul(attn_weights, V)

        # merge heads back
        out = out.transpose(1, 2).contiguous().view(B, T, self.d_model)
        return self.W_o(out)


class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()
        # expand then compress - standard transformer FFN
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),  # gelu works better than relu in practice
            nn.Dropout(0.1),
            nn.Linear(d_ff, d_model),
            nn.Dropout(0.1)
        )

    def forward(self, x):
        return self.net(x)


class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, d_ff):
        super().__init__()
        self.attn = MultiHeadAttention(d_model, n_heads)
        self.ff = FeedForward(d_model, d_ff)

        # pre-norm (modern style - applied before sublayer)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x, mask=None):
        # attention with residual connection
        x = x + self.attn(self.norm1(x), mask)
        # FFN with residual connection
        x = x + self.ff(self.norm2(x))
        return x


class MiniLLM(nn.Module):
    def __init__(self, vocab_size, d_model=128, n_heads=4, n_layers=4,
                 d_ff=512, max_seq_len=128, dropout=0.1):
        super().__init__()

        self.d_model = d_model
        self.max_seq_len = max_seq_len

        # token + position embeddings
        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        self.emb_dropout = nn.Dropout(dropout)

        # stack of transformer blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, d_ff)
            for _ in range(n_layers)
        ])

        self.norm = nn.LayerNorm(d_model)

        # final projection to vocab
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        # weight tying - share embedding and lm_head weights (common trick)
        self.lm_head.weight = self.token_emb.weight

        self._init_weights()
        print(f"MiniLLM ready | params: {self.count_params():,}")

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def make_causal_mask(self, T, device):
        # lower triangular mask - each token can only see itself and past tokens
        mask = torch.tril(torch.ones(T, T, device=device)).unsqueeze(0).unsqueeze(0)
        return mask

    def forward(self, x, targets=None):
        B, T = x.shape
        device = x.device

        positions = torch.arange(T, device=device).unsqueeze(0)
        tok_emb = self.token_emb(x)
        pos_emb = self.pos_emb(positions)
        out = self.emb_dropout(tok_emb + pos_emb)

        mask = self.make_causal_mask(T, device)

        for block in self.blocks:
            out = block(out, mask)

        out = self.norm(out)
        logits = self.lm_head(out)

        loss = None
        if targets is not None:
            # flatten for cross entropy
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1)
            )

        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens=50, temperature=0.8, top_k=40):
        self.eval()
        for _ in range(max_new_tokens):
            # crop to max context
            idx_cond = idx[:, -self.max_seq_len:]
            logits, _ = self(idx_cond)

            # only care about the last token prediction
            logits = logits[:, -1, :] / temperature

            # top-k sampling
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float('-inf')

            probs = F.softmax(logits, dim=-1)
            next_tok = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_tok], dim=1)

        return idx

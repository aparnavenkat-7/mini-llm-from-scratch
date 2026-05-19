# mini-llm — built from scratch

a tiny language model i built to understand how LLMs actually work under the hood. no frameworks beyond pytorch, everything implemented manually.

## what's inside

- `tokenizer.py` — BPE tokenizer trained from raw text, no HuggingFace
- `model.py` — full transformer: multi-head attention, FFN, residual connections, causal masking
- `train.py` — training loop with AdamW, cosine LR schedule, gradient clipping
- `generate.py` — load saved model and generate text from a prompt

## architecture

| component | detail |
|---|---|
| model type | decoder-only transformer (GPT-style) |
| layers | 4 transformer blocks |
| attention heads | 4 |
| d_model | 128 |
| d_ff | 512 |
| tokenizer | BPE (byte-pair encoding) |
| optimizer | AdamW |
| loss | cross-entropy (next token prediction) |

## how to run

```bash
pip install torch

# train the model
python train.py

# generate text
python generate.py "the model learns"
```

## concepts implemented

- **multi-head self-attention** with causal masking (so model can't cheat and look ahead)
- **positional embeddings** so model knows token order
- **pre-norm transformer blocks** (LayerNorm before attention, modern style)
- **residual connections** to prevent vanishing gradients
- **weight tying** between token embedding and LM head
- **top-k sampling** with temperature for text generation
- **BPE tokenizer** trained from scratch on the corpus
- **gradient clipping** to prevent exploding gradients
- **cosine LR schedule** with AdamW optimizer

## why i built this

understanding the math behind transformers is one thing. actually implementing attention, backprop, the training loop — that's where it really clicks.

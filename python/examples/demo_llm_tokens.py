"""A very small token language model: embedding, positions, one block, tied output.

The Python version of examples/demo_llm_tokens.cu. The data is a synthetic
cyclic stream (the next token is always the current one plus one), which
checks that the model learns, not how well it writes. Each update adds the
gradients of two small batches (gradient accumulation), clips their norm to
one and takes an AdamW step. --checkpoint names a file to resume from and
to save to.

    python demo_llm_tokens.py [--device cpu|gpu] [--steps 200] [--checkpoint FILE]
"""

import argparse
import os
import time

import numpy as np

import juzhen as jz
from juzhen import nn, optim

parser = argparse.ArgumentParser()
parser.add_argument("--device", default="gpu" if jz.has_gpu() else "cpu")
parser.add_argument("--steps", type=int, default=200)
parser.add_argument("--checkpoint", help="a file to resume from and to save to")
args = parser.parse_args()
device = args.device
jz.manual_seed(42)

vocab, dim, seq, batch, accumulation = 32, 16, 8, 2, 2

net = nn.Sequential(
    nn.Embedding(vocab, dim),
    nn.PositionEmbedding(seq),
    nn.Transformer(dim, dim, 4 * dim, seq, batch, heads=4, causal=True),
    nn.Linear(vocab, tied=True),                           # scores with the embedding table itself
    device=device)
opt = optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.01)

step = 0
if args.checkpoint and os.path.exists(args.checkpoint):
    step = int(jz.load_checkpoint(net, args.checkpoint)["step"])
    print(f"resumed from {args.checkpoint} at step {step}")

b_index = np.arange(batch).reshape(batch, 1)
t_index = np.arange(seq).reshape(1, seq)

start = time.time()
first = last = None
while step < args.steps:
    opt.zero_grad()
    total = 0.0
    for micro in range(accumulation):
        x = (step * 11 + micro * 5 + b_index * 3 + t_index) % vocab     # (batch, seq) token ids
        y = (x + 1) % vocab
        loss = nn.softmax_cross_entropy(net(x), y.reshape(-1))
        net.backward(loss.grad / accumulation)             # the gradients of the two batches add up
        total += loss.item() / accumulation
    opt.clip_grad_norm(1.0)
    opt.step()
    step += 1
    last = total
    if first is None:
        first = last
    if step == 1 or step % 25 == 0 or step == args.steps:
        print(f"step={step} token_loss={last:.4f}")

if args.checkpoint:
    jz.save_checkpoint(net, args.checkpoint, step=step)
    print(f"saved {args.checkpoint}")
if last is None:
    raise SystemExit(f"nothing to do: the checkpoint is already at step {step}")
print(f"[done] first_loss={first:.4f} final_loss={last:.4f} completed_steps={step}, "
      f"{jz.backend()} backend, {device}: {time.time() - start:.2f} s")
if args.steps >= 100 and first > 0 and not last < first * 0.7:
    raise SystemExit("synthetic token LM did not learn")

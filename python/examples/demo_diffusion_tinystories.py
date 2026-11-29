"""A masked discrete diffusion language model on TinyStories tokens.

The Python version of examples/demo_diffusion_tinystories.cu: the training
recipe of demo_discretediffusion.py (replace a random share t of the tokens
with [MASK], train a bidirectional transformer to recover them with a
cross-entropy weighted by 1/t) on word pieces instead of characters. The
evaluation batch is noised with a fixed seed, so successive evaluations can
be compared. At the end the model writes stories from a window of [MASK]
tokens, and continues the openings of held-out stories.

Tokens. --data DIR is the folder written by scripts/tinystories_prepare.py
(train.bin, val.bin, tokenizer.txt: BPE with 4096 pieces of the 2 GB
corpus), which is what the C++ demo trains on. Without it the script
downloads the validation file of TinyStories V2 (22 MB, 27000 stories) to
datasets/TinyStories and splits it into words and punctuation marks itself,
keeping the 4094 most frequent ones: a stand-in that needs no tokenizer
package, good for trying the model, not for comparing numbers with the C++
demo.

The default is a small model and 400 steps (a minute or two on a CPU: the
loss falls, the stories are word salad). --full is the model of the C++
demo (8 blocks of width 512 on windows of 256 tokens, 30000 steps), for a
GPU. Not ported: the batch mode that writes completions for
scripts/tinystories_gpteval.py.

    python demo_diffusion_tinystories.py [--device cpu|gpu] [--steps 400] [--full] [--data DIR]
"""

import argparse
import collections
import math
import os
import re
import sys
import time

import numpy as np

import juzhen as jz
from juzhen import nn, optim

import _data

parser = argparse.ArgumentParser()
parser.add_argument("--device", default="gpu" if jz.has_gpu() else "cpu")
parser.add_argument("--steps", type=int, help="training steps (default 400, with --full 30000)")
parser.add_argument("--full", action="store_true", help="the model of the C++ demo")
parser.add_argument("--data", default=os.environ.get("TS_DATA"),
                    help="folder with train.bin, val.bin and tokenizer.txt from scripts/tinystories_prepare.py")
parser.add_argument("--batch", type=int, help="windows per step (default 16, with --full 64)")
parser.add_argument("--checkpoint", help="save the best network to this file")
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()
device = args.device
jz.manual_seed(args.seed)
rng = np.random.default_rng(args.seed)
EOT = "<|endoftext|>"
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")               # a story may hold characters the console cannot show


def prepared(folder):
    """The tokens of scripts/tinystories_prepare.py: two uint16 files and the pieces of the tokenizer."""
    with open(os.path.join(folder, "tokenizer.txt"), encoding="utf-8") as f:
        count = int(f.readline().split()[1])                # "VOCAB n", then one escaped piece per line
        pieces = [re.sub(r"\\(.)", lambda m: {"n": "\n", "r": "\r"}.get(m.group(1), m.group(1)),
                         f.readline().rstrip("\n")) for _ in range(count)]
    train = np.memmap(os.path.join(folder, "train.bin"), dtype=np.uint16, mode="r")
    val = np.memmap(os.path.join(folder, "val.bin"), dtype=np.uint16, mode="r")

    def text(tokens):                                       # "▁" marks a leading space
        return "".join(pieces[t] for t in tokens if t < len(pieces)).replace("▁", " ").strip()

    return train, val, pieces, text, f"{folder} (BPE)"


def words_of_validation_file():
    """Stand-in tokens: the words and punctuation marks of the TinyStories V2 validation file."""
    path = _data.fetch("https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/"
                       "TinyStoriesV2-GPT4-valid.txt",
                       os.path.join(_data.folder(), "TinyStories", "TinyStoriesV2-GPT4-valid.txt"), 22_502_601)
    with open(path, encoding="utf-8") as f:
        found = re.findall(r"<\|endoftext\|>|[A-Za-z]+(?:'[a-z]+)?|[0-9]+|[^\sA-Za-z0-9]", f.read())
    top = [w for w, _ in collections.Counter(found).most_common(4096 - 1) if w != EOT][:4094]
    pieces = top + ["<unk>", EOT]
    number = {w: i for i, w in enumerate(pieces)}
    tokens = np.fromiter((number.get(w, len(top)) for w in found), dtype=np.uint16, count=len(found))
    split = len(tokens) * 9 // 10

    def text(tokens):
        joined = " ".join(pieces[t] for t in tokens if t < len(pieces))
        return re.sub(r" ([.,!?;:'”])", r"\1", joined)

    return tokens[:split], tokens[split:], pieces, text, f"{path} (words, {len(found)} tokens)"


train_ids, val_ids, pieces, to_text, source = prepared(args.data) if args.data else words_of_validation_file()
V = len(pieces)
MASK = V
eot_id = pieces.index(EOT) if EOT in pieces else -1

if args.full:
    seq_len, d_model, d_ff, heads, blocks, batch = 256, 512, 2048, 8, 8, args.batch or 64
    steps, log_every, patience, warmup = args.steps or 30000, 500, 12, 1000
else:
    seq_len, d_model, d_ff, heads, blocks, batch = 64, 128, 512, 4, 2, args.batch or 16
    steps = args.steps or 400
    log_every, patience, warmup = max(1, steps // 6), 12, max(1, steps // 10)
t_min, peak_lr = 1e-3, 5e-4
min_lr = peak_lr * 0.1
N = seq_len * batch


def lr_at(step):
    if step < warmup:
        return peak_lr * (step + 1) / warmup
    t = (step - warmup) / max(1, steps - warmup)
    return min_lr + 0.5 * (peak_lr - min_lr) * (1 + math.cos(math.pi * t))


def noised_batch(tokens, starts, r):
    """Windows with a share t of their tokens masked; t is stratified over (t_min, 1), one level per window."""
    clean = np.asarray(tokens[starts[0]:starts[0] + seq_len], dtype=np.int64)[None] if len(starts) == 1 else \
        np.stack([np.asarray(tokens[s:s + seq_len], dtype=np.int64) for s in starts])
    t = t_min + (1 - t_min) * (r.permutation(len(starts)) + r.random()) / len(starts)
    masked = r.random(clean.shape) < t[:, None]
    weights = masked / t[:, None] / clean.size
    return np.where(masked, MASK, clean), clean, masked, weights.reshape(-1, 1).astype(np.float32)


def evaluate(tokens, draws=4):
    """The bound in nats per token and the accuracy on masked tokens; the same windows and noise every time."""
    r = np.random.default_rng(1234)
    starts = (np.arange(batch) * (len(tokens) - seq_len)) // batch
    loss, right, total = 0.0, 0, 0
    for _ in range(draws):
        noised, clean, masked, weights = noised_batch(tokens, starts, r)
        logits = net.predict(noised)
        loss += nn.masked_softmax_cross_entropy(logits, clean.reshape(-1), weights).item() / draws
        guess = jz.argmax(logits).reshape(clean.shape)
        right += int((guess == clean)[masked].sum())
        total += int(masked.sum())
    return loss, 100 * right / max(1, total)


print(f"TinyStories masked-diffusion LM: {source}")
print(f"tokens: {len(train_ids)} train, {len(val_ids)} val; vocabulary {V} + 1 [MASK]")
print(f"Network: Embedding({V + 1}, {d_model}) + positions -> Transformer({d_model},{d_model},{d_ff},{heads}h, "
      f"bidirectional) x{blocks} -> Linear({V})")
print(f"Training: {batch} windows x {seq_len} tokens per step, up to {steps} steps, device {device}\n")

net = nn.Sequential(
    nn.Embedding(V + 1, d_model),
    nn.PositionEmbedding(seq_len),
    *[nn.Transformer(d_model, d_model, d_ff, seq_len, batch, heads=heads, causal=False) for _ in range(blocks)],
    nn.Linear(V),
    device=device)
opt = optim.AdamW(net.parameters(), lr=lr_at(0), weight_decay=0)

best, best_loss, best_step, stale = net.state_dict(), math.inf, 0, 0
start = time.perf_counter()
for step in range(steps):
    opt.lr = lr_at(step)
    noised, clean, _, weights = noised_batch(train_ids, rng.integers(0, len(train_ids) - seq_len, batch), rng)
    opt.zero_grad()
    loss = nn.masked_softmax_cross_entropy(net(noised), clean.reshape(-1), weights)
    net.backward(loss.grad)
    opt.step()

    if step % log_every == 0 or step == steps - 1:
        train_loss, _ = evaluate(train_ids)
        val_loss, val_acc = evaluate(val_ids)
        improved = val_loss < best_loss
        if improved:
            best, best_loss, best_step, stale = net.state_dict(), val_loss, step, 0
        else:
            stale += 1
        print(f"step {step:5d}  train_loss = {train_loss:.4f}  val_loss = {val_loss:.4f}  "
              f"val_ppl <= {math.exp(min(val_loss, 20)):8.1f}  val_acc = {val_acc:5.1f}%  lr = {lr_at(step):.2e}"
              f"{'  *best' if improved else ''}  ({time.perf_counter() - start:.0f} s)")
        if stale >= patience:
            print(f"Early stopping at step {step}: best val_loss = {best_loss:.4f} at step {best_step}.")
            break
train_seconds = time.perf_counter() - start

net.load_state_dict(best)
if args.checkpoint:
    jz.save_checkpoint(net, args.checkpoint, step=best_step)
    print(f"saved {args.checkpoint}")
generator = net.copy(batch_size=1)


def decode(tokens, T, temperature, noise_scale):
    """Uncover the masked positions of one window in T rounds, most confident first (MaskGIT-style)."""
    tokens = np.array(tokens)
    initial = int((tokens == MASK).sum())
    for k in range(1, T + 1):
        hidden = np.flatnonzero(tokens == MASK)
        if len(hidden) == 0:
            break
        scores = generator.predict(tokens).numpy()[hidden].astype(np.float64) / temperature
        p = np.exp(scores - scores.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        candidate = np.array([rng.choice(V, p=row) for row in p])
        confidence = np.log(np.maximum(p[np.arange(len(hidden)), candidate], 1e-9))
        gumbel = -np.log(-np.log(np.maximum(rng.random(len(hidden)), 1e-9)))
        confidence += noise_scale * (T - k) / T * gumbel
        keep_masked = 0 if k >= T else min(len(hidden), int(initial * math.cos(0.5 * math.pi * k / T)))
        reveal = np.argsort(-confidence)[:len(hidden) - keep_masked]
        tokens[hidden[reveal]] = candidate[reveal]
    return tokens


def until_eot(tokens, start):
    for i in range(start, len(tokens)):
        if tokens[i] == eot_id:
            return tokens[:i]
    return tokens


T_steps = seq_len // 4                                      # about four tokens per round
print(f"\n--- Unconditional generation (from all [MASK], {T_steps} denoising rounds) ---")
for k in range(2):
    print(f"[{k}] {to_text(until_eot(decode(np.full(seq_len, MASK), T_steps, 1.0, 2.0), 0))}\n")

prompt_len = 16
print("--- Prompt-conditioned generation (openings of held-out stories) ---")
for k in range(3):
    p = (k + 1) * len(val_ids) // 4
    while p + prompt_len + 1 < len(val_ids) and val_ids[p] != eot_id:   # a story starts after an end-of-text
        p += 1
    p += 1
    tokens = np.full(seq_len, MASK)
    tokens[:prompt_len] = val_ids[p:p + prompt_len]
    story = decode(tokens, T_steps, 0.8, 1.0)
    print(f"[seed]  {to_text(tokens[:prompt_len])}\n[story] {to_text(until_eot(story, prompt_len))}\n")

print(f"[done] val_loss {best_loss:.4f} nats per token (bound) at step {best_step} of {steps}, "
      f"{jz.backend()} backend, {device}: {train_seconds:.1f} s of training")

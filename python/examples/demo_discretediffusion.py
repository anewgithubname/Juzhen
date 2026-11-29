"""A masked (absorbing-state) discrete diffusion language model on characters.

The Python version of examples/demo_discretediffusion.cu, and the diffusion
counterpart of transformer_charlm.py. Instead of predicting the next
character, the network learns to denoise: a window of text is corrupted by
replacing a random share t of its characters with a [MASK] token, and a
bidirectional transformer (causal=False) is trained to recover them. Only
masked positions are supervised, each weighted by 1/t, which makes the loss
an upper bound on the negative log-likelihood (the MDLM bound for a linear
schedule), reported as bits per character. Generation starts from a window
of [MASK] tokens and uncovers it step by step, most confident positions
first; the second showcase fills a masked span inside real text.

The C++ demo feeds one-hot characters and positions through a Linear layer;
here the tokens are whole numbers and the network starts with nn.Embedding
and nn.PositionEmbedding, which is the same model without the multiplication
by a one-hot matrix.

The corpus is --corpus, else datasets/text8 (downloaded on first use, 31 MB),
else datasets/enwik8 or datasets/corpus.txt; with --no-download and none of
them, a short built-in passage. The default is a small model and 800 steps
(about a minute on a CPU, enough to see the loss fall but not to write
words); --full is the model and schedule of the C++ demo, for a GPU.

    python demo_discretediffusion.py [--device cpu|gpu] [--steps 800] [--full] [--corpus FILE]
"""

import argparse
import math
import os
import time

import numpy as np

import juzhen as jz
from juzhen import nn, optim

import _data

parser = argparse.ArgumentParser()
parser.add_argument("--device", default="gpu" if jz.has_gpu() else "cpu")
parser.add_argument("--steps", type=int, help="training steps (default 800, with --full 20000)")
parser.add_argument("--full", action="store_true", help="the model of the C++ demo: 8 blocks of width 512")
parser.add_argument("--corpus", help="a text file to train on")
parser.add_argument("--no-download", action="store_true", help="do not fetch text8")
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()
device = args.device
jz.manual_seed(args.seed)
rng = np.random.default_rng(args.seed)

ALICE = (
    "Alice was beginning to get very tired of sitting by her sister on the bank, and of having "
    "nothing to do: once or twice she had peeped into the book her sister was reading, but it had "
    "no pictures or conversations in it, and what is the use of a book, thought Alice, without "
    "pictures or conversations? So she was considering in her own mind, as well as she could, for "
    "the hot day made her feel very sleepy and stupid, whether the pleasure of making a daisy-chain "
    "would be worth the trouble of getting up and picking the daisies, when suddenly a White Rabbit "
    "with pink eyes ran close by her. There was nothing so very remarkable in that; nor did Alice "
    "think it so very much out of the way to hear the Rabbit say to itself, Oh dear! Oh dear! I "
    "shall be late! But when the Rabbit actually took a watch out of its waistcoat-pocket, and "
    "looked at it, and then hurried on, Alice started to her feet, for it flashed across her mind "
    "that she had never before seen a rabbit with either a waistcoat-pocket, or a watch to take out "
    "of it, and burning with curiosity, she ran across the field after it, and fortunately was just "
    "in time to see it pop down a large rabbit-hole under the hedge. In another moment down went "
    "Alice after it, never once considering how in the world she was to get out again. ")


def load_corpus():
    if args.corpus:
        if not os.path.exists(args.corpus) or os.path.getsize(args.corpus) <= 64:
            raise SystemExit(f"cannot read the corpus {args.corpus} (or it is too short)")
        return np.fromfile(args.corpus, dtype=np.uint8), args.corpus
    text8 = _data.text8(download=not args.no_download)
    for path in [text8] + [os.path.join(_data.folder(), n) for n in ("enwik8", "corpus.txt")]:
        if path and os.path.exists(path) and os.path.getsize(path) > 64:
            return np.fromfile(path, dtype=np.uint8), path
    return np.frombuffer(ALICE.encode(), dtype=np.uint8), "built in (Alice in Wonderland)"


def readable(codes):
    text = bytes(int(c) for c in codes).decode("latin-1")
    return "".join("/" if ch == "\n" else ch if " " <= ch < "\x7f" else "." for ch in text)


corpus, source = load_corpus()
symbols = np.unique(corpus)                      # the byte values that occur
V = len(symbols)
MASK = V                                         # one more token than the real vocabulary
code_to_id = np.zeros(256, dtype=np.uint8)
code_to_id[symbols] = np.arange(V)
ids = code_to_id[corpus]

if args.full:
    seq_len, d_model, d_ff, heads, blocks, batch = 128, 512, 2048, 8, 8, 128
    steps, log_every, patience, warmup = args.steps or 20000, 500, 12, 1000
else:
    seq_len, d_model, d_ff, heads, blocks, batch = 64, 128, 512, 4, 2, 32
    steps = args.steps or 800
    log_every, patience, warmup = max(1, steps // 6), 12, max(1, steps // 10)
t_min = 1e-3                                     # the smallest mask level (bounds the weight 1/t)
peak_lr = 5e-4
min_lr = peak_lr * 0.1

split = len(ids) * 9 // 10
train_lo, train_hi = 0, split - seq_len
val_lo, val_hi = split, len(ids) - seq_len
if train_hi <= train_lo or val_hi <= val_lo:
    raise SystemExit(f"the corpus is too small for seq_len={seq_len}")
batch = min(batch, train_hi - train_lo, val_hi - val_lo)
N = seq_len * batch


def lr_at(step):
    if step < warmup:
        return peak_lr * (step + 1) / warmup
    t = (step - warmup) / max(1, steps - warmup)
    return min_lr + 0.5 * (peak_lr - min_lr) * (1 + math.cos(math.pi * t))


def noised_batch(starts):
    """Windows of text with a share t of their tokens masked.

    The mask levels are stratified: one per window, spread evenly over
    (t_min, 1) and shuffled. Returns the noised tokens (batch x seq_len),
    the clean ones, which positions are masked and the weight of each token
    in the loss, (1/t) / N for masked positions and zero elsewhere.
    """
    clean = ids[starts[:, None] + np.arange(seq_len)].astype(np.int64)
    t = t_min + (1 - t_min) * (rng.permutation(len(starts)) + rng.random()) / len(starts)
    masked = rng.random(clean.shape) < t[:, None]
    weights = masked / t[:, None] / clean.size
    return np.where(masked, MASK, clean), clean, masked, weights.reshape(-1, 1).astype(np.float32)


def evaluate(lo, hi, draws=4):
    """The bound in nats per character and the accuracy on masked tokens, on evenly spaced windows."""
    starts = lo + (np.arange(batch) * (hi - lo)) // batch
    loss, right, total = 0.0, 0, 0
    for _ in range(draws):
        noised, clean, masked, weights = noised_batch(starts)
        logits = net.predict(noised)
        loss += nn.masked_softmax_cross_entropy(logits, clean.reshape(-1), weights).item() / draws
        guess = jz.argmax(logits).reshape(clean.shape)
        right += int((guess == clean)[masked].sum())
        total += int(masked.sum())
    return loss, loss / math.log(2), 100 * right / max(1, total)


print("=== Masked Discrete Diffusion Char-LM Demo ===")
print(f"Corpus: {source}, {len(ids)} characters, split at {split} (90/10)")
print(f"Vocabulary ({V} real symbols + 1 [MASK]): {readable(symbols)}")
print(f"Network: Embedding({V + 1}, {d_model}) + positions -> Transformer({d_model},{d_model},{d_ff},"
      f"{heads}h, bidirectional) x{blocks} -> Linear({V})")
print(f"Noising: each token becomes [MASK] with probability t ~ U({t_min}, 1); "
      f"loss = cross-entropy on masked tokens, weighted 1/t")
print(f"Training: {batch} windows x {seq_len} tokens per step, up to {steps} steps, device {device}\n")

net = nn.Sequential(
    nn.Embedding(V + 1, d_model),
    nn.PositionEmbedding(seq_len),
    *[nn.Transformer(d_model, d_model, d_ff, seq_len, batch, heads=heads, causal=False) for _ in range(blocks)],
    nn.Linear(V),                                # scores for the real characters only
    device=device)
opt = optim.AdamW(net.parameters(), lr=lr_at(0), weight_decay=0)

best, best_loss, best_step, stale = net.state_dict(), math.inf, 0, 0
start = time.perf_counter()
for step in range(steps):
    opt.lr = lr_at(step)
    noised, clean, _, weights = noised_batch(rng.integers(train_lo, train_hi, batch))
    opt.zero_grad()
    loss = nn.masked_softmax_cross_entropy(net(noised), clean.reshape(-1), weights)
    net.backward(loss.grad)
    opt.step()

    if step % log_every == 0 or step == steps - 1:
        _, train_bpc, _ = evaluate(train_lo, train_hi)
        val_loss, val_bpc, val_acc = evaluate(val_lo, val_hi)
        improved = val_loss < best_loss
        if improved:
            best, best_loss, best_step, stale = net.state_dict(), val_loss, step, 0
        else:
            stale += 1
        print(f"step {step:5d}  train_bpc = {train_bpc:.3f}  val_bpc = {val_bpc:.3f}  val_loss = {val_loss:.4f}  "
              f"val_acc = {val_acc:5.1f}%  lr = {lr_at(step):.2e}{'  *best' if improved else ''}  "
              f"({time.perf_counter() - start:.0f} s)")
        if stale >= patience:
            print(f"Early stopping at step {step}: best val_loss = {best_loss:.4f} at step {best_step}.")
            break
train_seconds = time.perf_counter() - start

# one window at a time for generation: the best weights in a batch-1 copy of the network
net.load_state_dict(best)
generator = net.copy(batch_size=1)


def decode(tokens, T, temperature, noise_scale):
    """Uncover the masked positions of one window in T steps (MaskGIT-style).

    Each step samples a character for every masked position, scores it by
    the log of its probability plus Gumbel noise that fades out, and keeps
    the best ones; a cosine schedule says how many stay masked.
    """
    tokens = np.array(tokens)
    initial = int((tokens == MASK).sum())
    for k in range(1, T + 1):
        hidden = np.flatnonzero(tokens == MASK)
        if len(hidden) == 0:
            break
        scores = generator.predict(tokens).numpy()[hidden] / temperature
        p = np.exp(scores - scores.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        candidate = np.array([rng.choice(V, p=row) for row in p])
        confidence = np.log(np.maximum(p[np.arange(len(hidden)), candidate], 1e-9))
        gumbel = -np.log(-np.log(np.maximum(rng.random(len(hidden)), 1e-9)))
        confidence += noise_scale * (T - k) / T * gumbel
        keep_masked = 0 if k >= T else min(len(hidden), int(initial * math.cos(0.5 * math.pi * k / T)))
        reveal = np.argsort(-confidence)[:len(hidden) - keep_masked]
        tokens[hidden[reveal]] = candidate[reveal]
    return "".join("?" if t == MASK else readable([symbols[t]]) for t in tokens)


T_steps = seq_len // 2                           # about two characters uncovered per step
print(f"\n--- Unconditional generation (from all [MASK], {T_steps} denoising steps) ---")
for k in range(3):
    print(f"  [{k}] \"{decode(np.full(seq_len, MASK), T_steps, 1.0, 2.0)}\"")

print("\n--- Infilling (context kept, middle masked) ---")
lo, hi = seq_len // 4, 3 * seq_len // 4
for k in range(2):
    off = val_lo + k * (val_hi - val_lo) // 2
    tokens = ids[off:off + seq_len].astype(np.int64)
    truth = readable(symbols[tokens])
    tokens[lo:hi] = MASK
    print(f"  truth:  \"{truth}\"")
    print(f"  filled: \"{decode(tokens, T_steps, 0.7, 1.0)}\"")
    print(f"  masked:  {' ' * lo}{'^' * (hi - lo)}\n")

print(f"[done] val_bpc {best_loss / math.log(2):.3f} (val_loss {best_loss:.4f}) at step {best_step} of {steps}, "
      f"{jz.backend()} backend, {device}: {train_seconds:.1f} s of training")

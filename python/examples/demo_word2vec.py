"""word2vec (skip-gram with negative sampling) on text8, with hand-written gradients.

The Python version of examples/demo_word2vec.cu: matrix operations only, no
layers. For a batch of B (center, context) pairs that share K negatives, with
one word vector per row,

    Vc = W_in[center]   (B x d)      Uo = W_out[context]   (B x d)
    Un = W_out[negatives]   (K x d)
    s+ = rowsum(Vc * Uo)   (B x 1)   S- = Vc Un^T   (B x K)
    L  = -sum log sigma(s+) - sum log sigma(-S-)

and, with g+ = sigma(s+) - 1 and G- = sigma(S-),

    dVc = Uo * g+ + G- Un      dUo = Vc * g+      dUn = G-^T Vc

--loss infonce replaces the sigmoids by a softmax over the positive and the
negatives with temperature --tau. The update is plain SGD on the mean
gradient with a learning rate that falls linearly.

Looking the vectors up is indexing (W_in[center]). Writing the gradients
back needs "add these rows to those rows of the table", which the Python
package has no operation for, so the update multiplies by a one-hot matrix
as the C++ demo does: W_in -= onehot(center)^T dVc * lr / B.

The corpus is datasets/text8 (downloaded on first use, 31 MB; 17 million
words). The default run is short (a vocabulary of 10000 words from the
first 20 MB, 1500 steps: a minute or two on a CPU) and only a beginning:
the loss falls and the numerals find each other (three -> seven two eight
...), but most neighbours are still noise and the analogies fail. The run
of the C++ demo is

    python demo_word2vec.py --vocab 30000 --dim 200 --megabytes 0 --steps 300000

    python demo_word2vec.py [--device cpu|gpu] [--steps 1500] [--weights FILE] [--interactive]
"""

import argparse
import collections
import os
import sys
import time

import numpy as np

import juzhen as jz
from juzhen import nn

import _data

parser = argparse.ArgumentParser()
parser.add_argument("--device", default="gpu" if jz.has_gpu() else "cpu")
parser.add_argument("--steps", type=int, default=1500)
parser.add_argument("--dim", type=int, default=100)
parser.add_argument("--vocab", type=int, default=10000)
parser.add_argument("--batch", type=int, default=1024)
parser.add_argument("--neg", type=int, default=64, help="negatives shared by a batch")
parser.add_argument("--window", type=int, default=8)
parser.add_argument("--lr", type=float, default=10.0)
parser.add_argument("--loss", default="nce", choices=["nce", "infonce"])
parser.add_argument("--tau", type=float, default=1.0, help="softmax temperature of --loss infonce")
parser.add_argument("--megabytes", type=int, default=20, help="read this much of the corpus; 0 for all of it")
parser.add_argument("--corpus", help="a text file of words separated by spaces (default: text8)")
parser.add_argument("--weights", help="an .npz file: load the vectors from it if it exists, else save them to it")
parser.add_argument("--interactive", action="store_true", help="ask for words and analogies at the end")
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()
device = args.device
jz.manual_seed(args.seed)
rng = np.random.default_rng(args.seed)
d, B, K = args.dim, args.batch, args.neg


def load_corpus():
    """The words (most frequent first, <unk> last), their counts and the subsampled stream of word numbers."""
    path = args.corpus or _data.text8()
    with open(path, "rb") as f:
        text = f.read(args.megabytes * 1_000_000 if args.megabytes else -1)
    tokens = text.decode("latin-1").split()
    if args.megabytes:
        tokens = tokens[:-1]                               # the last word may be cut in half
    total = len(tokens)
    top = collections.Counter(tokens).most_common(args.vocab - 1)
    words = [w for w, _ in top] + ["<unk>"]
    counts = np.array([c for _, c in top] + [0], dtype=np.float64)
    counts[-1] = max(1, total - counts.sum())
    number = {w: i for i, w in enumerate(words)}
    unk = len(words) - 1
    stream = np.fromiter((number.get(w, unk) for w in tokens), dtype=np.int32, count=total)
    # frequent words are dropped at random (Mikolov's subsampling, t = 1e-4)
    frequency = counts[stream] / total
    keep = (np.sqrt(frequency / 1e-4) + 1) * (1e-4 / frequency)
    stream = stream[rng.random(total) < keep]
    return path, words, counts, stream, total


start = time.time()
if args.weights and os.path.exists(args.weights):
    saved = np.load(args.weights)
    words, W = list(saved["words"]), saved["W_in"]
    print(f"loaded the vectors of {len(words)} words, dim {W.shape[1]}, from {args.weights}")
    summary = f"vectors from {args.weights}"
else:
    path, words, counts, stream, total = load_corpus()
    V = len(words)
    print(f"word2vec: skip-gram with negative sampling on {path}")
    print(f"corpus: {total} tokens, {len(stream)} after subsampling, vocabulary {V} ({time.time() - start:.0f} s)")
    print(f"model: dim {d}, batch {B}, {K} shared negatives, window {args.window}, steps {args.steps}, "
          f"lr {args.lr} (SGD on the mean gradient, linear decay), loss {args.loss}, device {device}\n")

    cumulative = np.cumsum(counts ** 0.75)                 # negatives are drawn in proportion to count^0.75
    W_in = (jz.rand(V, d, device=device) - 0.5) / d
    W_out = jz.zeros(V, d, device=device)
    log_every = max(1, args.steps // 20)
    first = last = None
    start = time.time()
    for step in range(args.steps):
        position = rng.integers(args.window, len(stream) - args.window, B)
        offset = rng.integers(1, args.window + 1, B) * rng.choice([-1, 1], B)
        center, context = stream[position], stream[position + offset]
        negatives = np.minimum(np.searchsorted(cumulative, rng.uniform(0, cumulative[-1], K), side="right"), V - 1)

        Vc, Uo, Un = W_in[center], W_out[context], W_out[negatives]
        s_pos = jz.sum(Vc * Uo, axis=1)                    # B x 1
        S_neg = Vc @ Un.T                                  # B x K
        want_loss = step % log_every == 0 or step == args.steps - 1
        if args.loss == "infonce":
            E = jz.exp((S_neg - s_pos) / args.tau)         # s_pos broadcasts over the K columns
            Z = jz.sum(E, axis=1) + 1                      # B x 1
            if want_loss:
                loss = jz.sum(jz.log(Z)).item() / B
            g_pos = (1 / Z - 1) / args.tau
            G_neg = E / Z / args.tau
        else:
            sig_pos, G_neg = jz.sigmoid(s_pos), jz.sigmoid(S_neg)
            if want_loss:
                loss = -(jz.sum(jz.log(sig_pos + 1e-12)).item() + jz.sum(jz.log(1 - G_neg + 1e-12)).item()) / B
            g_pos = sig_pos - 1

        lr = max(args.lr * (1 - step / args.steps), args.lr * 0.01)
        if want_loss:
            first = loss if first is None else first
            last = loss
            print(f"step {step:6d}  loss/pair = {loss:8.4f}  lr = {lr:.4f}  ({time.time() - start:.0f} s)")

        dVc = Uo * g_pos + G_neg @ Un                      # B x d
        dUo = Vc * g_pos
        dUn = G_neg.T @ Vc                                 # K x d
        # scatter the rows back into the tables: onehot^T (V x B) times the gradient (B x d)
        Xc, Xo, Xn = (nn.one_hot(i, V, device=device) for i in (center, context, negatives))
        W_in -= Xc.T @ dVc * (lr / B)
        W_out -= (Xo.T @ dUo + Xn.T @ dUn) * (lr / B)

    W = W_in.numpy()
    train_seconds = time.time() - start
    summary = (f"loss/pair {first:.4f} -> {last:.4f} after {args.steps} steps, "
               f"{jz.backend()} backend, {device}: {train_seconds:.1f} s of training")
    if args.weights:
        np.savez(args.weights, words=np.array(words), W_in=W)
        print(f"vectors saved to {args.weights}")

# ── nearest neighbours and analogies, with the vectors scaled to length one ──
Wn = W / (np.linalg.norm(W, axis=1, keepdims=True) + 1e-12)
number = {w: i for i, w in enumerate(words)}


def nearest(query, exclude, k):
    scores = Wn[:-1] @ query                               # never suggest <unk>
    scores[[i for i in exclude if i < len(scores)]] = -np.inf
    return [words[i] for i in np.argsort(-scores)[:k]]


def neighbours(word):
    if word not in number:
        return f"  '{word}' is not in the vocabulary"
    return f"  {word} -> " + " ".join(nearest(Wn[number[word]], [number[word]], 8))


def analogy(a, b, c, k=3):
    """The words closest to a - b + c, or None if one of the three is unknown."""
    if not all(w in number for w in (a, b, c)):
        return None
    ia, ib, ic = number[a], number[b], number[c]
    query = Wn[ia] - Wn[ib] + Wn[ic]
    return nearest(query / (np.linalg.norm(query) + 1e-12), [ia, ib, ic], k)


print("\nnearest neighbours:")
for word in ("cat", "king", "computer", "france", "three"):
    print(neighbours(word))

quiz = [("king", "man", "woman", "queen"), ("paris", "france", "italy", "rome"),
        ("bigger", "big", "small", "smaller"), ("brother", "he", "she", "sister"),
        ("london", "england", "germany", "berlin")]
print("\nanalogies (a - b + c = ?):")
hits = asked = 0
for a, b, c, answer in quiz:
    found = analogy(a, b, c)
    if found is None or answer not in number:
        continue
    asked += 1
    hits += answer in found
    print(f"  {a} - {b} + {c} = {' '.join(found)} {'[ok]' if answer in found else f'[expected: {answer}]'}")
print(f"analogy top-3 hits: {hits}/{asked}")

if args.interactive and sys.stdin.isatty():
    print("\ninteractive: `word` for neighbours, `a - b + c` for analogies, an empty line quits")
    while True:
        line = input("> ").strip().lower()
        if not line:
            break
        parts = line.split()
        if len(parts) == 5 and parts[1] == "-" and parts[3] == "+":
            found = analogy(parts[0], parts[2], parts[4], k=5)
            print("  one of the words is not in the vocabulary" if found is None else "  " + " ".join(found))
        else:
            print(neighbours(parts[0]))

print(f"\n[done] analogy top-3 hits {hits}/{asked}, {summary}")

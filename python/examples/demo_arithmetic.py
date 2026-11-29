"""A transformer that learns to add whole numbers, digit by digit.

The Python version of examples/demo_arithmetic.cu. A problem is a string of
fixed width, here for 3-digit operands:

    "012+037=9400"      a, b, then the sum with its digits REVERSED

Reversed, each digit of the answer depends on the operand digits above it
and on the carry from the digit just written, which is what a causal model
that writes left to right can do. Training is next-character prediction
over the whole string. The evaluation lets the model write the answer from
its own digits and counts a problem as solved only if every digit is right,
on pairs (a, b) that never occur in training, on sets sorted by the length
of the carry chain, and on a few edge cases such as 1 + 1.

The operands are drawn with a uniformly distributed number of digits, so
that short numbers with many leading zeros are trained on too.

The default is 3 digits with a small model, which starts to solve the task
within about 500 steps. The default 700 steps take a minute or two on a CPU
and solve the held-out sums; now and then an edge case is still wrong, which
--steps 1500 cures. The C++ demo is

    python demo_arithmetic.py --digits 5 --steps 12000        (d_model 512, 4 blocks; needs a GPU)

--checkpoint FILE saves the trained model, and a later run with the same
--digits and --seed loads it instead of training (--retrain trains anyway).

    python demo_arithmetic.py [--device cpu|gpu] [--steps 700] [--digits 3] [--checkpoint FILE]
"""

import argparse
import math
import os
import time

import numpy as np

import juzhen as jz
from juzhen import nn, optim

parser = argparse.ArgumentParser()
parser.add_argument("--device", default="gpu" if jz.has_gpu() else "cpu")
parser.add_argument("--steps", type=int, default=700)
parser.add_argument("--digits", type=int, default=3, help="digits of the operands (the C++ demo: 5)")
parser.add_argument("--d_model", type=int, help="default: 128, 256, 512 for 3, 4, 5 digits")
parser.add_argument("--blocks", type=int, help="default: 2, 3, 4 for 3, 4, 5 digits")
parser.add_argument("--batch", type=int, default=256)
parser.add_argument("--seed", type=int, default=1)
parser.add_argument("--checkpoint", help="load the trained model from this file if it exists, else save it there")
parser.add_argument("--retrain", action="store_true", help="train even if --checkpoint exists")
args = parser.parse_args()
device = args.device
jz.manual_seed(args.seed)
rng = np.random.default_rng(args.seed)

VOCAB = "0123456789+="
PLUS, EQUALS = 10, 11
n_digits = args.digits
ans_digits = n_digits + 1
prompt_len = 2 * n_digits + 2                    # "a..a+b..b="
seq_len = prompt_len + ans_digits - 1            # positions with a next character
V = len(VOCAB)

d_model = args.d_model or {3: 128, 4: 256}.get(n_digits, 512)
blocks = args.blocks or {3: 2, 4: 3}.get(n_digits, 4)
heads, d_ff = 8, 2 * d_model
batch = args.batch
log_every = max(1, min(1000, args.steps // 6))
peak_lr, min_lr, warmup = 1e-3, 1e-4, min(300, args.steps // 5)
max_operand = 10 ** n_digits


def lr_at(step):
    if step < warmup:
        return peak_lr * (step + 1) / warmup
    t = (step - warmup) / max(1, args.steps - warmup)
    return min_lr + 0.5 * (peak_lr - min_lr) * (1 + math.cos(math.pi * t))


def encode(a, b):
    """The token ids of "a+b=sum" for arrays of operands: (len(a), prompt_len + ans_digits)."""
    a, b = np.asarray(a, dtype=np.int64), np.asarray(b, dtype=np.int64)
    high_first = 10 ** np.arange(n_digits - 1, -1, -1)
    low_first = 10 ** np.arange(ans_digits)
    column = lambda token: np.full((len(a), 1), token, dtype=np.int64)
    return np.hstack([a[:, None] // high_first % 10, column(PLUS),
                      b[:, None] // high_first % 10, column(EQUALS),
                      (a + b)[:, None] // low_first % 10])


def sample_operands(n):
    """A uniformly distributed number of digits, then a value of exactly that length."""
    length = rng.integers(1, n_digits + 1, n)
    low = np.where(length == 1, 0, 10 ** (length - 1))
    return rng.integers(low, 10 ** length)


def max_carry_run(a, b):
    run = best = carry = 0
    for i in range(n_digits):
        s = a // 10 ** i % 10 + b // 10 ** i % 10 + carry
        carry = int(s >= 10)
        run = run + 1 if carry else 0
        best = max(best, run)
    return best


# Held-out pairs: a test set from the training distribution, and one set per carry-chain length.
held_out = set()
test_pairs = []
while len(test_pairs) < 16 * batch:
    a, b = (int(v) for v in sample_operands(2))
    if a * max_operand + b not in held_out:
        held_out.add(a * max_operand + b)
        test_pairs.append((a, b))
test_pairs = np.array(test_pairs)

carry_sets = [[] for _ in range(n_digits + 1)]
while any(len(s) < batch for s in carry_sets):
    a, b = (int(v) for v in rng.integers(0, max_operand, 2))
    run = max_carry_run(a, b)
    if len(carry_sets[run]) < batch and a * max_operand + b not in held_out:
        held_out.add(a * max_operand + b)
        carry_sets[run].append((a, b))
carry_sets = [np.array(s) for s in carry_sets]
held_out_keys = np.array(sorted(held_out))


def training_pairs():
    """A batch of problems, none of them held out."""
    a, b = sample_operands(batch), sample_operands(batch)
    while True:
        clash = np.isin(a * max_operand + b, held_out_keys)
        if not clash.any():
            return np.stack([a, b], axis=1)
        a[clash], b[clash] = sample_operands(clash.sum()), sample_operands(clash.sum())


net = nn.Sequential(
    nn.Embedding(V, d_model),
    nn.PositionEmbedding(seq_len),
    *[nn.Transformer(d_model, d_model, d_ff, seq_len, batch, heads=heads) for _ in range(blocks)],
    nn.Linear(V),
    device=device)
opt = optim.AdamW(net.parameters(), lr=lr_at(0), weight_decay=0)


def solve(pairs):
    """Let the model write the answers of `batch` problems from its own digits.

    Returns the predicted sums, the share of right digits and the share of problems with every digit right.
    """
    truth = encode(pairs[:, 0], pairs[:, 1])
    tokens = truth[:, :seq_len].copy()
    tokens[:, prompt_len:] = 0                             # the answer is not shown
    written = np.zeros((len(pairs), ans_digits), dtype=np.int64)
    for k in range(ans_digits):
        scores = net.predict(tokens).numpy().reshape(len(pairs), seq_len, V)
        written[:, k] = scores[:, prompt_len - 1 + k].argmax(1)
        if prompt_len + k < seq_len:
            tokens[:, prompt_len + k] = written[:, k]      # feed the digit back
    right = written == truth[:, prompt_len:]
    sums = (np.where(written < 10, written, 0) * 10 ** np.arange(ans_digits)).sum(1)
    return sums, 100 * right.mean(), 100 * right.all(1).mean()


print("=== Transformer Arithmetic Demo (learning a+b) ===")
example = "".join(VOCAB[i] for i in encode([12], [37])[0])
print(f"up to {n_digits}-digit operands, format e.g. \"{example}\" (12+37=49, answer reversed)")
print(f"Network: Embedding({V}, {d_model}) + positions -> Transformer({d_model},{d_model},{d_ff},{heads}h) "
      f"x{blocks} -> Linear({V})")
print(f"Training: {batch} problems x {seq_len} positions per step, {args.steps} steps, device {device}\n")

loaded = bool(args.checkpoint) and os.path.exists(args.checkpoint) and not args.retrain
if loaded:
    jz.load_checkpoint(net, args.checkpoint)
    print(f"Loaded the trained model from {args.checkpoint} (--retrain trains from scratch)")
    summary = f"model from {args.checkpoint}"
else:
    train_eval, val_eval = training_pairs(), test_pairs[:batch]
    best, best_exact, best_step = net.state_dict(), -1.0, 0
    start = time.time()
    for step in range(args.steps):
        opt.lr = lr_at(step)
        pairs = training_pairs()
        tokens = encode(pairs[:, 0], pairs[:, 1])
        opt.zero_grad()
        loss = nn.softmax_cross_entropy(net(tokens[:, :-1]), tokens[:, 1:].reshape(-1))
        net.backward(loss.grad)
        opt.step()

        if step % log_every == 0 or step == args.steps - 1:
            _, _, train_exact = solve(train_eval)
            _, val_digit, val_exact = solve(val_eval)
            improved = val_exact >= best_exact                 # on ties keep the latest weights
            if improved:
                best, best_exact, best_step = net.state_dict(), val_exact, step
            print(f"step {step:5d}  loss = {loss.item():.4f}  train_exact = {train_exact:5.1f}%  "
                  f"val_exact = {val_exact:5.1f}%  val_digit = {val_digit:5.1f}%  lr = {lr_at(step):.2e}"
                  f"{'  *best' if improved else ''}  ({time.time() - start:.0f} s)")
    train_seconds = time.time() - start

    net.load_state_dict(best)
    print(f"\nBest val exact-match {best_exact:.1f}% at step {best_step}")
    if args.checkpoint:
        jz.save_checkpoint(net, args.checkpoint, step=best_step)
        print(f"Saved the trained model to {args.checkpoint}")
    summary = (f"loss {loss.item():.4f} after {args.steps} steps, {jz.backend()} backend, {device}: "
               f"{train_seconds:.1f} s of training")

solved = sum(solve(test_pairs[i:i + batch])[2] * batch / 100 for i in range(0, len(test_pairs), batch))
final = 100 * solved / len(test_pairs)
print(f"Final: solved {solved:.0f} / {len(test_pairs)} held-out problems exactly ({final:.1f}%)")

print(f"\n--- Carry-chain robustness ({batch} unseen pairs per length) ---")
for run, pairs in enumerate(carry_sets):
    _, digit, exact = solve(pairs)
    a, b = pairs[0]
    print(f"  longest carry chain {run}:  exact = {exact:5.1f}%  digit = {digit:5.1f}%  (e.g. {a}+{b}={a + b})")

top = max_operand - 1
edge = [(1, 1), (0, 0), (0, 1), (9, 9), (top, 1), (top, top), (max_operand // 2, max_operand // 2),
        (int("12345"[:n_digits]), int("54321"[:n_digits]))]
padded = np.vstack([np.array(edge), rng.integers(0, max_operand, (batch - len(edge), 2))])
sums, _, _ = solve(padded)
print("\n--- Edge cases ---")
edge_right = 0
for (a, b), got in zip(edge, sums):
    edge_right += int(got == a + b)
    print(f"  {a:6d} + {b:6d} = {a + b:<7d} model: {got:<7d} [{'OK' if got == a + b else 'X'}]")

print(f"\n[done] {final:.1f}% of {len(test_pairs)} held-out {n_digits}-digit sums solved exactly, "
      f"{edge_right}/{len(edge)} edge cases, {summary}")

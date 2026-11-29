"""TinyStories: a transformer that writes short children's stories.

The Python version of examples/demo_tinystories.cu: the same data, the same
model sizes (8 causal transformer blocks of 512 features and 8 heads on
windows of 256 tokens, 29 million parameters), the same optimizer and
learning-rate schedule, the same sampling. The C++ demo feeds one-hot columns
through a linear layer; here the tokens are whole numbers and the network
starts with nn.Embedding and nn.PositionEmbedding, which compute the same
thing without the one-hot matrices. On an RTX 4090 a step of 64 x 256 tokens
takes 116 ms (141,000 tokens a second), the speed of the same network in C++;
benchmarks/tinystories_vs_cpp.md has the comparison.

The data is a folder with train.bin and val.bin (token ids, uint16) and
tokenizer.txt, made by scripts/tinystories_prepare.py from the TinyStories V2
text (the script says where the text comes from). The folder is --data, else
$TS_DATA, else the C++ demo's default.

The trained weights are kept in the C++ demo's cache file ($TS_WEIGHTS, else
tinystories.weights in the data folder). If the file is there, training is
skipped and the stories are written from it, whichever of the two programs
trained it. Delete it to retrain.

    TS_DATA=/data/tinystories python tinystories.py [--steps 30000] [--batch 64]
"""

import argparse
import math
import os
import time

import numpy as np

import juzhen as jz
from juzhen import nn, optim

SEQ_LEN, D_MODEL, D_K, D_FF, HEADS, BLOCKS = 256, 512, 512, 2048, 8, 8
PEAK_LR, WARMUP = 5e-4, 1000
MIN_LR = 0.1 * PEAK_LR
LOG_EVERY, PATIENCE, SAVE_EVERY = 500, 12, 5000
EOT = "<|endoftext|>"
WEIGHTS_MAGIC = 0x4A5A5453  # "JZTS", the C++ demo's cache
BLOCK_PARAMETERS = ("Wq", "Wk", "Wv", "Wo", "bo", "W1", "b1", "W2", "b2",
                    "ln1.gamma", "ln1.beta", "ln2.gamma", "ln2.beta")


# ----------------------------------------------------------------------
# Data


def load_vocab(path):
    """The token strings of tokenizer.txt: "VOCAB n", then one escaped token per line."""
    with open(path, encoding="utf-8", newline="\n") as f:
        count = int(f.readline().split()[1])
        lines = [f.readline().rstrip("\n") for _ in range(count)]
    escapes = {"n": "\n", "r": "\r"}
    vocab = []
    for line in lines:
        token, k = "", 0
        while k < len(line):
            if line[k] == "\\" and k + 1 < len(line):
                k += 1
                token += escapes.get(line[k], line[k])
            else:
                token += line[k]
            k += 1
        vocab.append(token)
    return vocab


def decode(ids, vocab):
    """Token ids as text. The tokenizer marks the space in front of a word with U+2581."""
    text = "".join(vocab[i] for i in ids).replace("▁", " ")
    return text[1:] if text.startswith(" ") else text


def windows(corpus, starts):
    """Inputs and next-token targets for the windows that begin at starts: two (batch, SEQ_LEN) arrays."""
    tokens = corpus[np.asarray(starts)[:, None] + np.arange(SEQ_LEN + 1)]
    return tokens[:, :-1], tokens[:, 1:]


# ----------------------------------------------------------------------
# Model


def build_model(vocab_size, batch, device):
    return nn.Sequential(
        nn.Embedding(vocab_size, D_MODEL, init=0.001),     # token ids -> vectors
        nn.PositionEmbedding(SEQ_LEN, init=0.001),         # + a learned vector per position
        *[nn.Transformer(D_MODEL, D_K, D_FF, SEQ_LEN, batch, heads=HEADS) for _ in range(BLOCKS)],
        nn.Linear(vocab_size, init=0.001),                 # a score for every token of the vocabulary
        device=device)


def lr_at(step, steps):
    """Linear warmup, then cosine decay to 10% of the peak."""
    if step < WARMUP:
        return PEAK_LR * (step + 1) / WARMUP
    t = (step - WARMUP) / (steps - WARMUP)
    return MIN_LR + 0.5 * (PEAK_LR - MIN_LR) * (1 + math.cos(math.pi * t))


# ----------------------------------------------------------------------
# The weight cache of the C++ demo: a header, then the matrices one after
# another, each as rows, cols, a transpose flag and the numbers column by
# column. The C++ embedding is one d_model x (V + SEQ_LEN) weight on one-hot
# columns plus a bias: its first V columns are the token table, the others
# (plus the bias) the position table.


def read_weights(path, vocab_size):
    """The cache as (state for build_model, validation loss, accuracy); None if it is for another model."""
    with open(path, "rb") as f:
        header = np.fromfile(f, np.int32, 8).tolist()
        if header != [WEIGHTS_MAGIC, vocab_size, SEQ_LEN, D_MODEL, D_K, D_FF, HEADS, BLOCKS]:
            return None
        val_loss, val_acc = np.fromfile(f, np.float32, 2).tolist()

        def matrix():
            rows, cols, transposed = np.fromfile(f, np.int32, 3).tolist()
            stored = np.fromfile(f, np.float32, rows * cols).reshape(cols, rows)
            return stored if transposed else stored.T

        weight, bias = matrix(), matrix()
        state = {"layer0.weight": weight[:, :vocab_size].T,
                 "layer1.weight": (weight[:, vocab_size:] + bias.reshape(-1, 1)).T}
        for k in range(2, 2 + BLOCKS):
            for name in BLOCK_PARAMETERS:
                state[f"layer{k}.{name}"] = matrix()
        state[f"layer{2 + BLOCKS}.weight"] = matrix()
        state[f"layer{2 + BLOCKS}.bias"] = matrix()
    return {name: np.ascontiguousarray(a) for name, a in state.items()}, val_loss, val_acc


def write_weights(path, state, vocab_size, val_loss, val_acc):
    """Write a state of build_model as the cache the C++ demo (and read_weights) loads."""
    def put(f, a):
        a = np.asarray(a, np.float32)
        np.array([a.shape[0], a.shape[1], 0], np.int32).tofile(f)
        a.T.tofile(f)                                       # column by column

    names = [f"layer{k}.{name}" for k in range(2, 2 + BLOCKS) for name in BLOCK_PARAMETERS]
    names += [f"layer{2 + BLOCKS}.weight", f"layer{2 + BLOCKS}.bias"]
    with open(path + ".tmp", "wb") as f:
        np.array([WEIGHTS_MAGIC, vocab_size, SEQ_LEN, D_MODEL, D_K, D_FF, HEADS, BLOCKS], np.int32).tofile(f)
        np.array([val_loss, val_acc], np.float32).tofile(f)
        put(f, np.hstack([state["layer0.weight"].T, state["layer1.weight"].T]))
        put(f, np.zeros((D_MODEL, 1)))
        for name in names:
            put(f, state[name])
    os.replace(path + ".tmp", path)                         # never leaves half a file behind


# ----------------------------------------------------------------------
# Training


def train(args, vocab_size, weights_path):
    """Train on random windows of train.bin; returns the best weights with their validation loss and accuracy."""
    train_ids = np.memmap(os.path.join(args.data, "train.bin"), dtype=np.uint16, mode="r")
    val_ids = np.fromfile(os.path.join(args.data, "val.bin"), dtype=np.uint16)
    train_hi, val_hi = len(train_ids) - SEQ_LEN - 1, len(val_ids) - SEQ_LEN - 1
    if train_hi <= 0 or val_hi <= 0:
        raise SystemExit("the corpus is too small")
    steps, batch = args.steps, args.batch
    tokens = batch * SEQ_LEN
    print(f"tokens: {len(train_ids)} train, {len(val_ids)} val")
    print(f"Network: Embedding({vocab_size}, {D_MODEL}) + positions -> Transformer({D_MODEL},{D_K},{D_FF},"
          f"{HEADS}h,causal) [x{BLOCKS}] -> Linear({vocab_size})")
    print(f"Training: batch {batch} x seq {SEQ_LEN} = {tokens} tokens/step, steps {steps}, "
          f"device {args.device}\n")

    rng = np.random.default_rng(args.seed)
    model = build_model(vocab_size, batch, args.device)
    opt = optim.AdamW(model.parameters(), lr=lr_at(0, steps), weight_decay=0)

    # a fixed, evenly spaced validation batch
    val_X, val_Y = windows(val_ids, (np.arange(batch) * val_hi / batch).astype(np.int64))

    def validate():
        logits = model.predict(val_X)                       # one row of scores per token
        return (nn.softmax_cross_entropy(logits, val_Y).item(),
                100 * (1 - nn.error_rate(logits, val_Y).item()))

    best, best_loss, best_acc, best_step, stale, saved_at = model.state_dict(), math.inf, 0.0, 0, 0, 0
    since, since_step = time.perf_counter(), 0
    for step in range(steps):
        opt.lr = lr_at(step, steps)
        X, Y = windows(train_ids, rng.integers(0, train_hi, batch))
        opt.zero_grad()
        loss = nn.softmax_cross_entropy(model(X), Y)        # Y: the number of each next token
        model.backward(loss.grad)
        opt.step()

        if step % LOG_EVERY == 0 or step == steps - 1:
            train_loss = loss.item()                        # reading a number waits for the GPU
            speed = (step + 1 - since_step) * tokens / (time.perf_counter() - since)
            val_loss, val_acc = validate()
            improved = val_loss < best_loss
            if improved:
                best, best_loss, best_acc, best_step, stale = model.state_dict(), val_loss, val_acc, step, 0
                if step - saved_at >= SAVE_EVERY:           # survives a crash
                    write_weights(weights_path, best, vocab_size, best_loss, best_acc)
                    saved_at = step
            else:
                stale += 1
            print(f"step {step:5d}   train_loss = {train_loss:.4f}   val_loss = {val_loss:.4f}   "
                  f"val_ppl = {math.exp(val_loss):7.2f}   val_acc = {val_acc:5.1f}%   "
                  f"lr = {lr_at(step, steps):.2e}   {speed:7.0f} tokens/s{'   *best' if improved else ''}",
                  flush=True)
            if stale >= PATIENCE:
                print(f"Early stopping at step {step} (best val_loss = {best_loss:.4f} at step {best_step}).")
                break
            since, since_step = time.perf_counter(), step + 1
    return best, best_loss, best_acc


# ----------------------------------------------------------------------
# Writing


def generate(net, context, eot, rng, length=250, temperature=0.8, top_k=40):
    """Continue the tokens of context: sample each next token from the top_k most likely ones.

    net takes one window of SEQ_LEN tokens; a shorter text is padded with eot
    on the left, a longer one slides. Stops at eot (the story is finished).
    """
    out = [int(t) for t in context]
    for _ in range(length):
        window = out[-SEQ_LEN:]
        window = [eot] * (SEQ_LEN - len(window)) + window
        scores = net.predict(np.array(window))[-1].numpy()[0]   # only the scores after the last token leave the device
        top = np.argpartition(scores, -top_k)[-top_k:]
        weights = np.exp((scores[top] - scores[top].max()) / temperature)
        token = int(rng.choice(top, p=weights / weights.sum()))
        if token == eot:
            break
        out.append(token)
    return out[len(context):]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", default=os.environ.get("TS_DATA") or "/mnt/external_hdd/data/nlp/tinystories",
                        help="the folder with train.bin, val.bin and tokenizer.txt")
    parser.add_argument("--weights", default=os.environ.get("TS_WEIGHTS"),
                        help="the weight cache (default: tinystories.weights in the data folder)")
    parser.add_argument("--device", default="gpu" if jz.has_gpu() else "cpu")
    parser.add_argument("--steps", type=int, default=30000)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    weights_path = args.weights or os.path.join(args.data, "tinystories.weights")

    jz.manual_seed(args.seed)
    vocab = load_vocab(os.path.join(args.data, "tokenizer.txt"))
    vocab_size = len(vocab)
    eot = vocab.index(EOT) if EOT in vocab else 0
    print(f"TinyStories token LM: vocab {vocab_size} (BPE), seq_len {SEQ_LEN}")

    cached = read_weights(weights_path, vocab_size) if os.path.exists(weights_path) else None
    if cached:
        state, val_loss, val_acc = cached
        print(f"Loaded weight cache {weights_path} (val_loss = {val_loss:.4f}, val_acc = {val_acc:.1f}%). "
              "Delete it to retrain.")
    else:
        if os.path.exists(weights_path):
            print("Weight cache is stale or invalid; retraining.")
        state, val_loss, val_acc = train(args, vocab_size, weights_path)
        write_weights(weights_path, state, vocab_size, val_loss, val_acc)
        print(f"Saved weight cache to {weights_path}")

    # one sequence at a time for writing: the same layers built for a batch of 1
    generator = build_model(vocab_size, 1, args.device)
    generator.load_state_dict(state)

    print("\n--- Sample stories (seeded from validation openings) ---")
    val_ids = np.fromfile(os.path.join(args.data, "val.bin"), dtype=np.uint16)
    rng = np.random.default_rng(args.seed)
    for k in range(3):
        p = (k + 1) * len(val_ids) // 4                     # find a story start: the token after an EOT
        while p + 9 < len(val_ids) and val_ids[p] != eot:
            p += 1
        seed = val_ids[p + 1:p + 9]
        start = time.perf_counter()
        story = generate(generator, seed, eot, rng)
        seconds = time.perf_counter() - start
        print(f"[seed]  {decode(seed, vocab)}\n[story] {decode(story, vocab)}")
        print(f"        ({len(story)} tokens, {1000 * seconds / max(1, len(story)):.1f} ms per token)\n")


if __name__ == "__main__":
    main()

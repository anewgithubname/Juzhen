"""python/examples/tinystories.py against examples/demo_tinystories.cu: the same losses? the same speed?

The measuring half on the Python side. The C++ half is a copy of the demo that tinystories_cpp_probe.py
makes (it prints the loss of every step, writes its starting weights and the windows it drew, and
times its steps). Results and how they were made: tinystories_vs_cpp.md.

    python tinystories_vs_cpp.py train   [--model embedding|onehot] [--init FILE] [--order cpp|numpy]
                                         [--lr cpp|python] [--offsets FILE] [--probe K] [--steps N]
                                         [--time-from W] [--segments] [--compile] [--profile]
    python tinystories_vs_cpp.py weights FILE [--stories] [--cpp-sampling]
    python tinystories_vs_cpp.py seed    FILE

train runs the training step of the example. --model onehot is the C++ demo layer for layer (one-hot
columns into a Linear layer, one-hot targets), --model embedding the example's network. --init starts
from weights the C++ probe wrote (TS_INIT_OUT), --order cpp draws the windows as the C++ demo does
(std::mt19937 and libstdc++'s uniform_int_distribution), --offsets checks them against the ones the
probe wrote, --lr cpp rounds the learning rate as the C++ demo does (it computes the warmup in single
precision, Python in double: the last bit differs at some steps). --probe prints the loss of the first
K steps; the timings never read the loss. --zero-embedding-bias (with --model onehot) puts the bias of
the first layer back to zero after every step: the example's network has no such bias.

weights loads a cache the C++ demo trained, computes the validation loss the C++ demo stored in it,
and writes stories; with --cpp-sampling it draws as the C++ demo does, so the stories should be the
same token for token.

seed builds the networks in the order the C++ demo does after jz.manual_seed(42) and compares the
starting weights with the ones the C++ probe wrote to FILE.
"""

import argparse
import math
import os
import subprocess
import sys
import time

import numpy as np

import juzhen as jz
from juzhen import nn, optim

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "examples"))
import tinystories as ts  # noqa: E402

SEQ, D = ts.SEQ_LEN, ts.D_MODEL


class CppRandom:
    """std::mt19937 with a seed, and the two libstdc++ distributions the C++ demo draws from it."""

    def __init__(self, seed):
        self.bits = np.random.RandomState(seed)._bit_generator   # MT19937 seeded as std::mt19937(seed)

    def below(self, n, count):
        """count draws of std::uniform_int_distribution<long>(0, n - 1), n < 2^32 (gcc 11 and later)."""
        out = np.empty(count, np.int64)
        for i in range(count):
            product = int(self.bits.random_raw()) * n
            if product & 0xFFFFFFFF < n:
                threshold = (2 ** 32 - n) % n
                while product & 0xFFFFFFFF < threshold:
                    product = int(self.bits.random_raw()) * n
            out[i] = product >> 32
        return out

    def uniform(self):
        """One draw of std::uniform_real_distribution<float>(0, 1)."""
        u = np.float32(int(self.bits.random_raw())) / np.float32(2 ** 32)
        return u if u < 1 else np.nextafter(np.float32(1), np.float32(0))


def lr_cpp(step, steps):
    """The learning rate as the C++ demo computes it: the warmup in single precision."""
    f = np.float32
    peak = f(ts.PEAK_LR)
    if step < ts.WARMUP:
        return float(peak * f(step + 1) / f(ts.WARMUP))
    low = float(peak * f(0.1))
    t = (step - ts.WARMUP) / (steps - ts.WARMUP)
    return float(f(low + 0.5 * (float(peak) - low) * (1.0 + math.cos(math.pi * t))))


def raw_matrices(path):
    """The matrices of a C++ weight cache in file order, with its header."""
    with open(path, "rb") as f:
        header = np.fromfile(f, np.int32, 8).tolist()
        val = np.fromfile(f, np.float32, 2).tolist()
        out = []
        while True:
            shape = np.fromfile(f, np.int32, 3).tolist()
            if len(shape) < 3:
                break
            rows, cols, transposed = shape
            stored = np.fromfile(f, np.float32, rows * cols).reshape(cols, rows)
            out.append(np.ascontiguousarray(stored if transposed else stored.T))
    return header, val, out


def gpu_memory():
    """MiB of GPU memory this process holds, as nvidia-smi reports it (None if it does not say)."""
    try:
        rows = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True, timeout=20).stdout.splitlines()
    except (OSError, subprocess.SubprocessError):
        return None
    for row in rows:
        pid, used = (v.strip() for v in row.split(","))
        if int(pid) == os.getpid():
            return int(used)
    return None


def onehot_model(V, batch, device, init=0.001):
    """The C++ demo layer for layer: one-hot (token, position) columns through a Linear layer with a bias."""
    return nn.Sequential(
        nn.Linear(V + SEQ, D, init=init),
        *[nn.Transformer(D, ts.D_K, ts.D_FF, SEQ, batch, heads=ts.HEADS) for _ in range(ts.BLOCKS)],
        nn.Linear(V, init=init),
        device=device)


def train(args):
    jz.manual_seed(args.seed)
    vocab = ts.load_vocab(os.path.join(args.data, "tokenizer.txt"))
    V = len(vocab)
    train_ids = np.memmap(os.path.join(args.data, "train.bin"), dtype=np.uint16, mode="r")
    train_hi = len(train_ids) - SEQ - 1
    batch, steps = args.batch, args.steps
    N = batch * SEQ

    if args.model == "embedding":
        model = ts.build_model(V, batch, args.device)
        if args.init:
            state, _, _ = ts.read_weights(args.init, V)
            model.load_state_dict(state)
    else:
        model = onehot_model(V, batch, args.device)
        positions = jz.array(np.tile(np.eye(SEQ, dtype=np.float32), (batch, 1)), device=args.device)
        if args.init:
            _, _, matrices = raw_matrices(args.init)
            params = model.parameters()
            assert len(params) == len(matrices), (len(params), len(matrices))
            model.load_state_dict({p.name: m.reshape(p.shape) for p, m in zip(params, matrices)})
    lr_at = lr_cpp if args.lr == "cpp" else ts.lr_at
    opt = optim.AdamW(model.parameters(), lr=lr_at(0, steps), weight_decay=0)

    first_bias = zero_bias = None
    if args.zero_embedding_bias:
        first_bias = next(p for p in model.parameters() if p.name == "layer0.bias")
        zero_bias = jz.zeros(*first_bias.shape, device=args.device)

    cpp = CppRandom(args.seed)
    rng = np.random.default_rng(args.seed)
    recorded = np.fromfile(args.offsets, np.int64).reshape(-1, batch) if args.offsets else None
    same_order = 0

    def make_batch(step):
        nonlocal same_order
        starts = cpp.below(train_hi, batch) if args.order == "cpp" else rng.integers(0, train_hi, batch)
        if recorded is not None and step < len(recorded):
            same_order += int(np.array_equal(starts, recorded[step]))
        X, Y = ts.windows(train_ids, starts)
        if args.model == "onehot":
            X = jz.hstack([nn.one_hot(X.reshape(-1), V, device=args.device), positions])
            Y = nn.one_hot(Y.reshape(-1), V, device=args.device)
        return X, Y

    def step_as_written(X, Y, lr):
        opt.lr = lr
        opt.zero_grad()
        loss = nn.softmax_cross_entropy(model(X), Y)
        model.backward(loss.grad)
        opt.step()
        return loss

    train_step = jz.compile(step_as_written) if args.compile else step_as_written

    print(f"python {sys.version.split()[0]}, juzhen from {os.path.dirname(jz.__file__)}, backend {jz.backend()}")
    print(f"model {args.model}, order {args.order}, lr {args.lr}, init {args.init or 'own'}, compile {args.compile}, "
          f"batch {batch} x seq {SEQ} = {N} tokens/step, steps {steps}", flush=True)

    part_ms, host_ms, part_steps = [0.0] * 5, [0.0] * 5, 0
    timed_from = None
    for step in range(steps):
        if step == args.time_from:
            jz.synchronize()
            timed_from = time.perf_counter()
        if step == steps - 1 and timed_from is not None and step > args.time_from:
            jz.synchronize()
            ms = 1000 * (time.perf_counter() - timed_from) / (step - args.time_from)
            print(f"TIMING steps {args.time_from}..{step - 1}: {ms:.3f} ms/step, {1000 * N / ms:.0f} tokens/s")
            if args.segments:
                names = ("batch", "forward", "loss+backward", "update")
                for title, ms5 in ((f"SEGMENTS ({part_steps} steps, waiting for the GPU after each part)", part_ms),
                                   ("HOST (the same parts until the calls return, before waiting)", host_ms)):
                    ms4 = ms5[:2] + [ms5[2] + ms5[3]] + ms5[4:]     # the C++ probe times loss and backward together
                    print(title + " " + "  ".join(f"{n} {t / part_steps:.3f}" for n, t in zip(names, ms4))
                          + f" ms   (loss {ms5[2] / part_steps:.3f}, backward {ms5[3] / part_steps:.3f})")
            print(f"GPU_MEMORY {gpu_memory()} MiB", flush=True)

        if args.segments and timed_from is not None and step < steps - 1:
            # the step of step_as_written, part by part
            jz.synchronize()
            last = time.perf_counter()

            def mark(part):
                nonlocal last
                before_wait = time.perf_counter()
                jz.synchronize()
                after_wait = time.perf_counter()
                host_ms[part] += 1000 * (before_wait - last)
                part_ms[part] += 1000 * (after_wait - last)
                last = after_wait

            opt.lr = lr_at(step, steps)
            X, Y = make_batch(step)
            mark(0)
            opt.zero_grad()
            out = model(X)
            mark(1)
            loss = nn.softmax_cross_entropy(out, Y)
            mark(2)
            model.backward(loss.grad)
            mark(3)
            opt.step()
            mark(4)
            part_steps += 1
        else:
            X, Y = make_batch(step)
            loss = train_step(X, Y, lr_at(step, steps))
        if first_bias is not None:
            first_bias.assign(zero_bias)
        if step < args.probe:
            print(f"probe step {step} loss {loss.item():.9g}", flush=True)

    if recorded is not None:
        print(f"ORDER the windows of {same_order} of the first {min(steps, len(recorded))} steps are the ones "
              "the C++ probe drew")
    if args.profile and args.compile:
        X, Y = make_batch(steps)
        train_step.profile(X, Y, lr_at(steps - 1, steps), repeat=5)
    if args.save:
        if args.model != "embedding":
            raise SystemExit("--save writes the example's network (--model embedding)")
        ts.write_weights(args.save, model.state_dict(), V, -1.0, -1.0)
        print("saved", args.save)


def seed(args):
    """Do jz.manual_seed(42) and the C++ demo's GPUSampler(42) give the same starting weights?"""
    jz.manual_seed(args.seed)
    V = len(ts.load_vocab(os.path.join(args.data, "tokenizer.txt")))
    onehot_model(V, 1, args.device, init="auto")            # the C++ demo builds its batch-1 network first
    model = onehot_model(V, args.batch, args.device)
    _, _, matrices = raw_matrices(args.file)
    params = model.parameters()
    same = 0
    for p, m in zip(params, matrices):
        mine = p.value.numpy()
        equal = np.array_equal(mine, m.reshape(mine.shape))
        same += equal
        if not equal:
            apart = np.abs(mine - m.reshape(mine.shape)).max()
            print(f"  {p.name} {mine.shape}: differs, max |difference| {apart:.3g}, "
                  f"std {mine.std():.4g} (python) {m.std():.4g} (C++)")
    print(f"SEED {same} of {len(params)} starting parameters are bit for bit the ones of the C++ demo")


def cpp_sample(scores, cpp, temperature=0.8, top_k=40):
    """The C++ demo's draw from the last row of scores, in its float arithmetic."""
    order = np.argsort(-scores, kind="stable")[:top_k]
    ranked = scores[order].astype(np.float32)
    weights = np.exp((ranked - ranked[0]) / np.float32(temperature), dtype=np.float32)
    cdf = np.cumsum(weights, dtype=np.float32)
    draw = cpp.uniform() * cdf[-1]
    hit = np.nonzero(draw <= cdf)[0]
    return int(order[hit[0]] if len(hit) else order[-1])


def weights(args):
    vocab = ts.load_vocab(os.path.join(args.data, "tokenizer.txt"))
    V = len(vocab)
    eot = vocab.index(ts.EOT)
    val_ids = np.fromfile(os.path.join(args.data, "val.bin"), dtype=np.uint16)
    state, val_loss, val_acc = ts.read_weights(args.file, V)
    print(f"cache {args.file}: the C++ demo stored val_loss = {val_loss:.9g}, val_acc = {val_acc:.9g}%")

    batch = args.batch
    model = ts.build_model(V, batch, args.device)
    model.load_state_dict(state)
    val_hi = len(val_ids) - SEQ - 1
    X, Y = ts.windows(val_ids, (np.arange(batch) * val_hi / batch).astype(np.int64))
    logits = model.predict(X)
    loss = nn.softmax_cross_entropy(logits, Y).item()
    acc = 100 * (1 - nn.error_rate(logits, Y).item())
    print(f"VALIDATION python on the same weights and windows: val_loss = {loss:.9g}, val_acc = {acc:.9g}% "
          f"(difference {loss - val_loss:+.3g}, {acc - val_acc:+.3g})")
    for _ in range(3):
        jz.synchronize()
        t0 = time.perf_counter()
        kept = model.state_dict()
        t1 = time.perf_counter()
        model.load_state_dict(kept)
        jz.synchronize()
        t2 = time.perf_counter()
        print(f"SNAPSHOT state_dict() {1000 * (t1 - t0):.0f} ms, load_state_dict() {1000 * (t2 - t1):.0f} ms "
              f"({sum(a.nbytes for a in kept.values()) / 2 ** 20:.0f} MB of weights)")
    if not args.stories:
        return
    del model
    generator = ts.build_model(V, 1, args.device)
    generator.load_state_dict(state)
    cpp, rng = CppRandom(args.seed), np.random.default_rng(args.seed)
    for k in range(3):
        p = (k + 1) * len(val_ids) // 4
        while p + 9 < len(val_ids) and val_ids[p] != eot:
            p += 1
        seed = val_ids[p + 1:p + 9]
        jz.synchronize()
        start = time.perf_counter()
        if args.cpp_sampling:
            out = [int(t) for t in seed]
            for _ in range(250):
                window = out[-SEQ:]
                window = [eot] * (SEQ - len(window)) + window
                token = cpp_sample(generator.predict(np.array(window))[-1].numpy()[0], cpp)
                if token == eot:
                    break
                out.append(token)
            story = out[len(seed):]
        else:
            story = ts.generate(generator, seed, eot, rng)
        ms = 1000 * (time.perf_counter() - start)
        print(f"GENERATION {len(story)} tokens in {ms:.1f} ms: {ms / max(1, len(story)):.3f} ms/token")
        print(f"[seed]  {ts.decode(seed, vocab)}\n[story] {ts.decode(story, vocab)}\n", flush=True)
    print(f"GPU_MEMORY {gpu_memory()} MiB")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=("train", "weights", "seed"))
    parser.add_argument("file", nargs="?", help="weights: the cache to load")
    parser.add_argument("--data", default=os.environ.get("TS_DATA") or "/mnt/external_hdd/data/nlp/tinystories")
    parser.add_argument("--device", default="gpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--model", choices=("embedding", "onehot"), default="embedding")
    parser.add_argument("--init")
    parser.add_argument("--order", choices=("cpp", "numpy"), default="cpp")
    parser.add_argument("--offsets")
    parser.add_argument("--lr", choices=("python", "cpp"), default="python")
    parser.add_argument("--zero-embedding-bias", action="store_true")
    parser.add_argument("--probe", type=int, default=0)
    parser.add_argument("--time-from", type=int, default=-1)
    parser.add_argument("--segments", action="store_true")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--save")
    parser.add_argument("--stories", action="store_true")
    parser.add_argument("--cpp-sampling", action="store_true")
    args = parser.parse_args()
    if args.what != "train" and not args.file:
        parser.error(f"{args.what} needs the cache file")
    if args.what == "weights":
        weights(args)
    elif args.what == "seed":
        seed(args)
    else:
        train(args)


if __name__ == "__main__":
    main()

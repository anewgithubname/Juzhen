# TinyStories in Python against the C++ demo

`python/examples/tinystories.py` is the Python version of `examples/demo_tinystories.cu`.
This file records how the two compare on one machine: do they compute the same
numbers, are they equally fast, does the Python one write stories, and what was the
Python API like to write it with.

Short answers: the same numbers bit for bit wherever the two are the same
computation; the same speed (Python's own code is about 0.25 ms of a 116 ms step);
stories come out, slightly faster per token than from C++; the API fits the task,
with the fixed batch size of `nn.Transformer` the main thing in the way.

## What was run

Measured on 2026-11-29 on an RTX 4090 (24 GB, driver 595.99), Ryzen 7 5800X3D, Ubuntu 24.04.

- Python: the released wheel `pyjuzhen-cu12` 0.1.1 from PyPI with NVIDIA's CUDA 12.9
  packages (cuBLAS 12.9.3), Python 3.12.3, numpy 2.5.5.
- C++: this repository at 30d4057, Release, gcc 13.3, CUDA toolkit 12.6 (cuBLAS 12.6.4).
- Data: TinyStories V2 (GPT-4 split) through `scripts/tinystories_prepare.py`: a BPE
  tokenizer of 4096 tokens, 506,926,295 training and 5,117,573 validation tokens.
- Settings: the demo's. 64 windows of 256 tokens per step (16,384 tokens), 8 causal
  blocks of 512 features with 8 heads, AdamW without weight decay, 1000 steps of
  warmup to 5e-4, then a cosine to 5e-5. 29.5 million parameters.

Four programs:

| name | what it is |
|---|---|
| C++ demo | `demo_tinystories.cu`: one-hot (token, position) columns into a `LinearLayer`, one-hot targets |
| C++ twin | the demo with the network of the Python example: `EmbeddingLayer` and `PositionEmbeddingLayer` on integer ids, the loss on class numbers (`tinystories_cpp_probe.py --token-layers`) |
| Python example | `tinystories.py`: `nn.Embedding`, `nn.PositionEmbedding`, class numbers |
| Python one-hot | the C++ demo layer for layer through the Python API (`tinystories_vs_cpp.py --model onehot`) |

The Python example is not the C++ demo layer for layer. The demo's first layer is
`W x + b` on a one-hot column, which is `W[:, token] + W[:, V + position] + b`; the
example computes `E[token] + P[position]`. These are the same functions (`b` folds
into `P`), but the demo trains one vector more, so AdamW takes another path. The
twin and the one-hot variant are there to compare like with like.

## 1. The same numbers?

The C++ probe writes its starting weights and the windows it draws, and prints the
loss of each of 300 training steps with 9 digits (enough to name a float exactly).
The Python side starts from those weights and draws the same windows: std::mt19937
and libstdc++'s `uniform_int_distribution` are redone on numpy's MT19937, and all
300 batches came out the same as the ones the probe wrote.

| compared | losses equal to all 9 digits | afterwards |
|---|---|---|
| C++ demo, two runs | all 300 steps | |
| Python one-hot, two runs | all 300 | |
| Python example, two runs | all 300 | |
| C++ twin, two runs | all 300 | |
| C++ demo with cuBLAS 12.6 and with 12.9 | all 300 | |
| **C++ demo and Python one-hot**, learning rate rounded as in C++ | **all 300** | |
| **C++ twin and Python example**, learning rate rounded as in C++ | **all 300** | |
| C++ demo and Python one-hot, learning rate as Python computes it | steps 0 to 13 | 2e-6 by step 99, 7e-4 by 199, 3e-3 by 299 |
| C++ twin and Python example, learning rate as Python computes it | steps 0 to 18 | 1e-6 by step 99, 7e-4 by 199, 2e-3 by 299 |
| C++ demo and Python example | step 0 only | 5e-3 in the first ten steps, 0.15 by 299 |
| Python example and Python one-hot with its bias put back to zero after every step | steps 0 to 9 | 2e-6 by step 49, 1e-3 by 299 |

One run each unless it says two; every program repeats itself exactly, so one is enough.

What the table says:

- **Python and C++ compute the same thing bit for bit**, with the wheel from PyPI
  on one side and a local build with another compiler and another cuBLAS on the
  other.
- **The learning rate is the one place where they part.** The demo computes the
  warmup in single precision (`peak_lr * (float)(step + 1) / (float)warmup_steps`),
  Python in double and rounds once. The two floats differ in the last bit at 565 of
  the 1000 warmup steps, the first time at step 4. That shows in the loss from
  step 14 (7th digit) and grows to 3e-3 after 300 steps: training is chaotic, both
  curves are equally right. Whoever compares curves has to round the same way
  (`--lr cpp`).
- **The example against the demo itself differs from step 1**, by the bias
  described above and nothing else: with the bias held at zero the one-hot network
  follows the example for ten steps and then leaves in the 7th digit (a matrix
  product and a table lookup add up the gradient in different orders). After 300
  steps on the same batches the demo is at 4.378 and the example at 4.329.

Also checked:

- **The same seed gives the same starting weights.** After `jz.manual_seed(42)`,
  building the networks in the demo's order, all 108 parameter matrices are bit for
  bit those of the C++ demo with `GPUSampler(42)` (`tinystories_vs_cpp.py seed`),
  although the two use different cuRAND versions.
- **The forward pass on trained weights.** Python loads the cache the C++ demo
  wrote after 1000 steps and computes the validation loss on the demo's windows:
  2.70498133 and 41.9677734 % correct, the two numbers C++ stored.
- **Stories.** With the C++ draw redone in Python (the same mt19937,
  `uniform_real_distribution<float>`, float sums), the three stories from those
  weights are the C++ demo's character for character (185, 243 and 162 tokens).
- **The weight cache both ways.** The example reads and writes the demo's cache
  file. The C++ demo wrote stories from weights Python trained, Python from
  weights C++ trained.
- **End to end**, each with its own starting weights and windows: after 1000 steps
  the example has a validation loss of 2.7077 (42.1 %), the C++ demo 2.7050
  (42.0 %). One run each.

## 2. Speed

Steps 100 to 398 of a 400-step run timed as a whole, the GPU synchronized at both
ends, no loss read in between. Runs during which another process computed on the
card are left out (a dozen such runs took 118 to 160 ms and were repeated).

| program | runs | ms per step, median (range) | tokens per second | GPU memory |
|---|---|---|---|---|
| C++ demo (one-hot) | 6 | 127.2 (126.7 to 127.3) | 128,800 | 12,040 MiB |
| C++ twin (token layers) | 4 | 115.2 (114.2 to 115.3) | 142,200 | 10,796 MiB |
| C++ twin on cuBLAS 12.9 | 2 | 115.5 (115.4 to 115.5) | 141,900 | 10,796 MiB |
| **Python example** | 6 | **116.4** (116.1 to 116.8) | **140,800** | 10,106 MiB |
| Python example, step under `@jz.compile` | 6 | 116.4 (116.2 to 116.6) | 140,800 | 10,362 MiB |
| Python one-hot | 6 | 136.6 (136.4 to 136.7) | 119,900 | 11,944 MiB |
| Python one-hot, step under `@jz.compile` | 2 | 136.6 (136.6 to 136.7) | 119,900 | 11,944 MiB |

GPU memory is what nvidia-smi reports for the process, at its peak.

- **The Python example runs at the speed of the same program in C++**: 116.4 against
  115.2 ms, 1 % apart. It is 8 % faster than the C++ demo, because the token layers
  are: no one-hot matrices (two of them, 285 and 268 MB, every step) and no matrix
  product with a 4352-wide one-hot input.
- **Where the Python time goes.** A profile of 200 steps puts 0.11 ms per step in
  numpy (cutting the 64 windows out of the memory-mapped corpus), 0.03 ms in the
  loop itself and under 0.1 ms in juzhen's Python code (checking the ids and the
  class numbers, 0.02 ms, is the largest part). Everything else is inside the six
  C++ calls. Until those calls return, the forward pass takes 1.51 ms in Python and
  1.41 ms in the twin, the update 0.24 ms in both. So Python's own share is about
  0.25 ms of 116 ms. The other 0.9 ms are GPU time in the forward and backward
  passes (42.3 and 73.0 ms against 41.9 and 72.6 ms), about 0.3 ms of them cuBLAS
  12.9; the rest belongs to the two builds (the wheel carries kernels for six GPU
  generations, the local build for this card) and was not looked into.
- **`@jz.compile` on the training step changes nothing** (116.4 ms either way, as
  expected: the step is six calls into C++, there are no temporaries to save). It
  does take the step as it is written, with numpy integer arrays and the learning
  rate as arguments. Its `profile()`:

  ```
  opt.lr = lr                               0.0023 ms    0.0%
  opt.zero_grad()                           0.2354 ms    0.2%
  t1 = model(X)                            42.2713 ms   36.1%
  t2, t3 = softmax_cross_entropy(t1, Y)     1.3268 ms    1.1%
  t4 = model.backward(t3)                  72.0785 ms   61.6%
  n5 = opt.step()                           1.0568 ms    0.9%
  ```
- **Python one-hot is 9.4 ms slower than the C++ demo** it copies. Most of it is
  building the inputs: `nn.one_hot` twice and `jz.hstack` make and copy three large
  matrices where the demo fills two with small kernels (8.2 ms against 0.6 ms).
  Nobody should write the model this way in Python; it is here for the comparison.
  (In both languages the loss on a one-hot matrix costs 8.9 ms where the loss on
  class numbers costs 1.3 ms.)
- **With token ids the step waits for the GPU inside `backward`** (in C++ as well:
  71.6 of its 71.6 ms pass before the call returns, where the one-hot network
  returns after 2.5 ms and lets the GPU work on). The ids and class numbers go to
  the device with a synchronous `cudaMemcpy` (`ml/ids.hpp`), which waits for what
  is queued. It costs nothing here, the GPU is the limit, but the host cannot
  prepare the next batch meanwhile.

The parts of a step, synchronized after each (one undisturbed run each; ms):

| | batch | forward | loss + backward | update |
|---|---|---|---|---|
| C++ demo | 0.63 | 42.91 | 82.87 | 1.03 |
| C++ twin | 0.22 | 41.91 | 72.63 | 1.05 |
| Python example | 0.11 | 42.26 | 72.98 (1.33 + 71.65) | 1.05 |
| Python one-hot | 8.18 | 44.05 | 83.70 (8.89 + 74.81) | 1.03 |

## 3. Stories

After 1000 steps (two minutes) the example writes this from the opening "One day, a
brave little boy went for": "a walk. The girl was singing with her new friends. She
also had a new friend who was the boy. ..." (the C++ demo after the same 1000 steps
is at the same level).

Time per generated token, three stories of up to 250 tokens from the same weights,
three runs each:

| program | ms per token |
|---|---|
| C++ demo | 3.04 to 3.06 (first story 3.37 to 3.41) |
| Python example | 2.6 to 2.7 (first story 3.3 to 3.4) |
| Python example as first written, with `scores[-1].topk(40)` on the device | 4.5 |

A token costs one forward pass over the whole window of 256 tokens (2.55 ms) in
both. Python is faster because it brings one row of scores to the host
(`scores[-1].numpy()`, 0.02 ms) where the demo brings all 256 x 4096 (0.6 ms).
`Matrix.topk(40)` on one row of 4096 on the GPU takes 1.8 ms (15 ms for all 256
rows); numpy's `argpartition` on the host row takes 0.01 ms, so the example uses
that.

## 4. The Python API for this task

What went well:

- The model is five lines. Tokens and targets are numpy integer arrays of shape
  (batch, seq_len), straight from `np.memmap` as uint16; no one-hot matrices.
- The numbers are the C++ numbers and the speed is the C++ speed (above).
- Mistakes get an answer that says what to do: 14 wrong calls tried on a small
  copy of the model (ids as floats, labels of the wrong shape, `loss.backward()`,
  another batch size, a short prompt, ...) were each refused with the cause and
  the call to write instead.
- `state_dict()` gives numpy arrays by name, so reading and writing the C++ demo's
  cache took 40 lines of numpy, and one weight file serves both languages.

What was in the way, most important first:

1. **`nn.Transformer` is built for one batch size.** The network takes exactly
   64 x 256 rows. Writing stories needs a second network for a batch of 1
   (`build_model(V, 1)` and `load_state_dict`, or `model.copy(batch_size=1)`), the
   validation batch must have exactly 64 windows, and the last, smaller batch of a
   pass over a data set cannot be evaluated. `nn.LayerNorm` already takes any
   number of rows; the transformer block should too (any number of sequences,
   buffers made on first use).
2. **Sequences have exactly `seq_len` tokens, and generation recomputes the whole
   window for every token.** A prompt of 8 tokens has to be padded to 256 (the demo
   pads with end-of-text on the left) and each new token is a full forward pass of
   256. A causal block could take a shorter sequence as it is; with that alone the
   first tokens of a story would cost a fraction. Keeping the keys and values of
   the tokens already seen would make every token cheap. This is the same in C++.
3. **`jz.topk` on the GPU is slow**: 1.8 ms for the 40 largest of one row of 4096,
   more than half of a forward pass of the whole model. It reads like the natural
   call for sampling and cost 40 % of the generation speed until it was replaced.
4. **There is no sampling function.** Top-k and temperature are four lines of
   numpy on the host. `nn.sample(scores, temperature=, top_k=)` (or
   `jz.multinomial`) would be what a beginner looks for.
5. **A layer cannot be written in Python**, so the demo's own first layer (lookup
   plus bias) can only be had as one-hot columns into `nn.Linear`, 9 ms per step
   slower than in C++. An option `bias=True` on `nn.Embedding` is not worth it for
   this alone; the real gap is the known one (no layers of one's own).
6. **A parameter cannot be frozen**: `p.trainable` is read-only. (It came up when
   testing the bias; fine-tuning needs it.)
7. **Parameter names are positions** (`layer2.Wq`). Putting a layer in front
   renames everything behind it, and mapping the C++ cache needed index arithmetic.
   Names for layers (`nn.Sequential(embed=..., ...)`) would make states portable.
8. **A snapshot of the weights goes through the host**: `state_dict()` takes
   25 to 65 ms and `load_state_dict()` 90 to 105 ms for these 113 MB. Fine for
   "keep the best every 500 steps"; an average of the weights over the steps would
   need `p.value.copy()` and `p.assign()` by hand.
9. **Things a PyTorch user reaches for and does not find**: `model.eval()`,
   `model.to()`, `no_grad`, `nn.Dropout`, a parameter count. None is needed here
   (`predict()` is the forward pass without bookkeeping), but each is a plain
   AttributeError. `net.num_parameters()` would be cheap.
10. **Not a fault, but a trap when comparing with C++**: the learning rate in
    double (see 1). And `model.backward(loss.grad)` called twice adds the gradient
    twice without a word, which is how accumulation works.

Suggestions, most important first:

1. Let `nn.Transformer` take any number of sequences, and sequences shorter than
   `seq_len`. It removes the second network, the padding and most of the cost of
   short prompts.
2. Make `topk` on the GPU fast for a few rows, and add a sampling function.
3. Move the C++ demo to the token layers: 9 % faster, 1.2 GB less GPU memory, and
   the two languages then run the same program (today the fair C++ partner of the
   Python example exists only as the twin made by `tinystories_cpp_probe.py`).
4. Do not let the upload of a few thousand ids wait for the GPU (an asynchronous
   copy from pinned memory), so the host can prepare the next batch.
5. Names for layers; a way to freeze a parameter; `num_parameters()`.
6. One checkpoint format for the C++ demos and Python. The demos each write their
   own cache; `jz.save_checkpoint` is the format of `ml/checkpoint.hpp`. If the
   demo used that, Python would read its weights with one call.

## How to repeat it

```
export TS_DATA=/data/tinystories            # the two text files go here, see scripts/tinystories_prepare.py
python scripts/tinystories_prepare.py       # 100 s: tokenizer.txt, train.bin (1.0 GB), val.bin

# the C++ side: the demo, and its two measuring copies
python python/benchmarks/tinystories_cpp_probe.py examples/demo_tinystories.cu examples/demo_tinystories_probe.cu
python python/benchmarks/tinystories_cpp_probe.py examples/demo_tinystories.cu examples/demo_tinystories_twin.cu --token-layers
#   add GENERATE_PROJ lines for the two next to demo_tinystories in CMakeLists.txt, build

# loss curves: 300 steps from the same weights and windows
TS_INIT_OUT=init.weights TS_OFFSETS_OUT=offsets.bin TS_PROBE_STEPS=300 STEPS=300 ./demo_tinystories_probe > cpp.out
TS_INIT_IN=init.weights TS_PROBE_STEPS=300 STEPS=300 ./demo_tinystories_twin > twin.out
python python/benchmarks/tinystories_vs_cpp.py train --model onehot --lr cpp --init init.weights \
       --offsets offsets.bin --probe 300 --steps 300        # the "probe step" lines equal those of cpp.out
python python/benchmarks/tinystories_vs_cpp.py train --model embedding --lr cpp --init init.weights \
       --probe 300 --steps 300                              # ... those of twin.out
python python/benchmarks/tinystories_vs_cpp.py seed init.weights

# speed
STEPS=400 TS_TIME_FROM=100 TS_LOG_EVERY=1000000 [TS_SEGMENTS=1] ./demo_tinystories_probe      # or _twin
python python/benchmarks/tinystories_vs_cpp.py train --steps 400 --time-from 100 [--segments] [--compile [--profile]]

# trained weights and stories
STEPS=1000 TS_WEIGHTS=cpp.weights ./demo_tinystories
python python/benchmarks/tinystories_vs_cpp.py weights cpp.weights --stories --cpp-sampling
python python/examples/tinystories.py --steps 1000 --weights py.weights
TS_WEIGHTS=py.weights ./demo_tinystories                    # C++ writes stories from Python's weights
```

## Not done

- Training to the end (30,000 steps, about an hour): both were stopped at 1000 steps.
- Any other machine or backend; the CPU (a step of this model is far too slow there).
- Where the 0.6 ms of GPU time between the wheel and the local build come from.
- The disturbed runs were repeated, not explained; another job shared the card at times.

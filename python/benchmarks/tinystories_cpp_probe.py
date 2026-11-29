"""The measuring copies of examples/demo_tinystories.cu that tinystories_vs_cpp.py is compared with.

    python tinystories_cpp_probe.py <demo_tinystories.cu> <probe.cu>                  the demo, measured
    python tinystories_cpp_probe.py <demo_tinystories.cu> <twin.cu> --token-layers    the Python example in C++

The probe trains the demo's network with the demo's statements. What it adds is switched on by
environment variables and does nothing without them:

  TS_INIT_OUT=file      write the starting weights of the training network (the demo's cache format)
  TS_PROBE_STEPS=k      print the training loss of the first k steps (reads it from the GPU every step)
  TS_OFFSETS_OUT=file   write the window starts of those k steps (int64)
  TS_LOG_EVERY=n        validate every n steps instead of every 500
  TS_TIME_FROM=w        time the steps w .. steps-2 as a whole, the GPU synchronized at both ends
  TS_SEGMENTS=1         also synchronize after each part of a step and add the parts up

It also prints the time of each story it writes.

--token-layers gives the network of python/examples/tinystories.py instead: EmbeddingLayer and
PositionEmbeddingLayer on integer ids in place of the LinearLayer on one-hot columns, and the loss on
class numbers. That copy only trains; TS_INIT_IN=file starts it from weights the probe wrote.

To build one, put the copy into examples/ and add a GENERATE_PROJ line for it next to the demo's in
CMakeLists.txt. Every replacement must match the demo exactly once: the script stops if the demo has
changed under it.
"""
import sys

if len(sys.argv) < 3:
    sys.exit(__doc__)
src, dst = sys.argv[1], sys.argv[2]
token_layers = "--token-layers" in sys.argv[3:]
s = open(src, "rb").read().decode("utf-8").replace("\r\n", "\n")


def sub(old, new, count=1):
    global s
    if s.count(old) != count:
        sys.exit(f"expected {count} of this in the source, found {s.count(old)}:\n{old}")
    s = s.replace(old, new)


# ----------------------------------------------------------------------
# the probe

sub('''        const int log_every = 500;
''', '''        int log_every = 500;
        if (const char* s = getenv("TS_LOG_EVERY")) log_every = max(1, atoi(s));
        int probe_steps = 0, time_from = -1;
        if (const char* s = getenv("TS_PROBE_STEPS")) probe_steps = atoi(s);
        if (const char* s = getenv("TS_TIME_FROM")) time_from = atoi(s);
        const bool segments = getenv("TS_SEGMENTS") != nullptr;
        FILE* offs_fp = getenv("TS_OFFSETS_OUT") ? fopen(getenv("TS_OFFSETS_OUT"), "wb") : nullptr;
        auto sync = [&]() {
#ifdef CUDA
            cudaDeviceSynchronize();
#endif
        };
        Clock::time_point timed_from;
        double seg_ms[4] = {0, 0, 0, 0}, host_ms[4] = {0, 0, 0, 0};
        int seg_steps = 0;
''')

sub('''        LinearLayer<FLOAT> proj(V, cfg.d_model, N, Init::normal(0.001f));
''', '''        LinearLayer<FLOAT> proj(V, cfg.d_model, N, Init::normal(0.001f));
        if (const char* p = getenv("TS_INIT_OUT"))
            save_cached_weights(p, cfg, V, -1, -1, embed, blocks, proj);
''')

sub('''        for (int step = 0; step < steps; ++step) {
            optimizer.set_lr(lr_at(step));

            for (int b = 0; b < batch; ++b) offs[b] = pick(global_rand_gen);
            fill_ids(train_ids, offs);
            auto X = make_X(xids);
            auto Y = make_Y(yids);

            optimizer.zero_grad();
            const auto& logits = trainnn.eval(X);
            trainnn.backward(softmax_cross_entropy(logits, Y).grad);
            optimizer.step();
''', '''        for (int step = 0; step < steps; ++step) {
            if (step == time_from) { sync(); timed_from = Clock::now(); }
            if (step == steps - 1 && time_from >= 0 && step > time_from) {
                sync();
                const double ms = time_in_ms(timed_from, Clock::now()) / (step - time_from);
                printf("TIMING steps %d..%d: %.3f ms/step, %.0f tokens/s\\n", time_from, step - 1, ms,
                       1000.0 * N / ms);
                if (segments) {
                    printf("SEGMENTS (%d steps, waiting for the GPU after each part) batch %.3f  forward %.3f  "
                           "loss+backward %.3f  update %.3f ms\\n", seg_steps, seg_ms[0] / seg_steps,
                           seg_ms[1] / seg_steps, seg_ms[2] / seg_steps, seg_ms[3] / seg_steps);
                    printf("HOST (the same parts until the calls return, before waiting) batch %.3f  forward %.3f  "
                           "loss+backward %.3f  update %.3f ms\\n", host_ms[0] / seg_steps,
                           host_ms[1] / seg_steps, host_ms[2] / seg_steps, host_ms[3] / seg_steps);
                }
            }
            const bool seg = segments && step >= time_from && time_from >= 0 && step < steps - 1;
            Clock::time_point last;
            auto mark = [&](int part) {
                if (!seg) return;
                const auto before_wait = Clock::now();
                sync();
                const auto after_wait = Clock::now();
                host_ms[part] += time_in_ms(last, before_wait);
                seg_ms[part] += time_in_ms(last, after_wait);
                last = after_wait;
            };
            if (seg) { sync(); last = Clock::now(); }
            optimizer.set_lr(lr_at(step));

            for (int b = 0; b < batch; ++b) offs[b] = pick(global_rand_gen);
            if (offs_fp && step < probe_steps) fwrite(offs.data(), sizeof(long), offs.size(), offs_fp);
            fill_ids(train_ids, offs);
            auto X = make_X(xids);
            auto Y = make_Y(yids);
            mark(0);

            optimizer.zero_grad();
            const auto& logits = trainnn.eval(X);
            mark(1);
            if (step < probe_steps) {
                auto ce = softmax_cross_entropy(logits, Y);
                printf("probe step %d loss %.9g\\n", step, as_host(ce.value).elem(0, 0));
                trainnn.backward(std::move(ce.grad));
            } else {
                trainnn.backward(softmax_cross_entropy(logits, Y).grad);
            }
            mark(2);
            optimizer.step();
            mark(3);
            if (seg) seg_steps++;
            if (offs_fp && step + 1 == probe_steps) { fclose(offs_fp); offs_fp = nullptr; }
''')

sub('''        auto gen = generate(seed, 250, 0.8f, 40);
''', '''        const auto g0 = Clock::now();
        auto gen = generate(seed, 250, 0.8f, 40);
        const double gen_ms = time_in_ms(g0, Clock::now());
        printf("GENERATION %zu tokens in %.1f ms: %.3f ms/token\\n", gen.size(), gen_ms,
               gen_ms / max<size_t>(1, gen.size()));
''')

# ----------------------------------------------------------------------
# the network of the Python example

if not token_layers:
    open(dst, "wb").write(s.encode("utf-8"))
    print("wrote", dst)
    sys.exit(0)

sub('#include "../ml/layer.hpp"\n', '#include "../ml/layer.hpp"\n#include "../ml/embedding.hpp"\n')

sub('''        LinearLayer<FLOAT> embed(cfg.d_model, in_dim, N, Init::normal(0.001f));
''', '''        EmbeddingLayer<FLOAT> tok(V, cfg.d_model, Init::normal(0.001f));
        PositionEmbeddingLayer<FLOAT> posl(seq_len, cfg.d_model, Init::normal(0.001f));
        LinearLayer<FLOAT> embed(cfg.d_model, in_dim, 1);   // only to read the one-hot demo's weights
''')

sub('''        if (const char* p = getenv("TS_INIT_OUT"))
            save_cached_weights(p, cfg, V, -1, -1, embed, blocks, proj);
''', '''        if (const char* p = getenv("TS_INIT_IN")) {
            FILE* fp = fopen(p, "rb");
            float unused_loss, unused_acc;
            if (!fp || !read_cache_header(fp, cfg, V, unused_loss, unused_acc)) {
                cout << "cannot read TS_INIT_IN" << endl;
                return 1;
            }
            load_cached_weights(fp, cfg.num_blocks, embed, blocks, proj);
            fclose(fp);
            // the one-hot weight is [token table | position table] transposed; its bias starts at zero
            const Matrix<float> W = as_host(embed.W());
            Matrix<float> E("E", V, cfg.d_model), P("P", seq_len, cfg.d_model);
            for (int r = 0; r < cfg.d_model; ++r) {
                for (int v = 0; v < V; ++v) E.elem(v, r) = W.elem(r, v);
                for (int t = 0; t < seq_len; ++t) P.elem(t, r) = W.elem(r, V + t);
            }
            tok.W() = Matrix<FLOAT>(E);
            posl.W() = Matrix<FLOAT>(P);
            cout << "twin: starting weights from " << p << endl;
        }
''')

sub('''        Sequential<FLOAT> trainnn(build_net(blocks, embed, proj));
''', '''        list<Layer<FLOAT>*> token_net;
        token_net.push_back(&proj);
        for (int i = cfg.num_blocks - 1; i >= 0; --i) token_net.push_back(blocks[i].get());
        token_net.push_back(&posl);
        token_net.push_back(&tok);
        Sequential<FLOAT> trainnn(token_net);
''')

sub('''        Matrix<float> xids("xids", 1, N), yids("yids", 1, N);
''', '''        Matrix<float> xids("xids", 1, N), yids("yids", 1, N);
        Matrix<int> x("x", seq_len, batch), y("y", seq_len, batch);   // one sequence per column
        auto fill_xy = [&]() {
            for (int i = 0; i < N; ++i) {
                x.elem(i % seq_len, i / seq_len) = (int)xids.elem(0, i);
                y.elem(i % seq_len, i / seq_len) = (int)yids.elem(0, i);
            }
        };
''')

sub('''            auto X = make_X(xids);
            auto Y = make_Y(yids);
            auto net = build_net(blocks, embed, proj);
            const float loss = as_host(softmax_cross_entropy(forward(net, X), Y).value).elem(0, 0);
''', '''            fill_xy();
            const float loss = as_host(softmax_cross_entropy(trainnn.eval(x), y).value).elem(0, 0);
''')

sub('''            auto X = make_X(xids);
            auto Y = make_Y(yids);
            mark(0);
''', '''            fill_xy();
            mark(0);
''')
sub("            const auto& logits = trainnn.eval(X);\n", "            const auto& logits = trainnn.eval(x);\n")
sub("softmax_cross_entropy(logits, Y)", "softmax_cross_entropy(logits, y)", count=2)

sub('''        restore_best();
        val_loss = best_loss;
''', '''        cout << "twin: training only" << endl;
        return 0;
        restore_best();
        val_loss = best_loss;
''')

open(dst, "wb").write(s.encode("utf-8"))
print("wrote", dst)

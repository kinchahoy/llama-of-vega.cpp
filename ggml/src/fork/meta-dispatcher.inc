// part of ggml-backend-meta.cpp, included there

// Persistent worker pool that issues one lane's graph_compute_async per thread, so all
// lanes of a subgraph start together instead of in device order. See the comment on
// ggml_backend_meta_context::parallel_dispatch for the measurement that motivates it.
//
// Wait strategy: a SHORT bounded spin to catch the fast case without a syscall, then BLOCK
// on a condition variable. An earlier version spun indefinitely, which pegged one core per
// worker - 7 of 16 cores at 8 lanes - because the idle gap between fork-joins is roughly
// token_time/n_subgraphs, on the order of 160 us. That is far too long to busy-wait, and
// it is antisocial on a shared machine. The ~5-10 us wake cost is small against the
// per-lane issue cost the pool exists to overlap (about 200 us of stagger at 8 lanes).
//
// Thread safety: ggml_cuda_set_device resolves the current device through cudaGetDevice,
// which is thread-local in the CUDA/HIP runtime, and every per-lane backend owns its own
// context, streams, graph cache and memory pool. Lanes therefore share no mutable state.
struct ggml_backend_meta_lane_dispatcher {
    struct job {
        ggml_backend_t backend = nullptr;
        ggml_cgraph *  cgraph  = nullptr;
        ggml_status    status  = GGML_STATUS_SUCCESS;
    };

    std::vector<std::thread> workers;
    std::vector<job>         jobs;
    std::atomic<uint64_t>    generation{0};
    std::atomic<uint32_t>    remaining{0};
    std::atomic<bool>        stop{false};

    std::mutex              mtx;
    std::condition_variable cv_work;   // main -> workers
    std::condition_variable cv_done;   // workers -> main

    static const int spin_iters = 512;

    ~ggml_backend_meta_lane_dispatcher() { shutdown(); }

    void shutdown() {
        if (workers.empty()) {
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mtx);
            stop.store(true, std::memory_order_release);
            generation.fetch_add(1, std::memory_order_release);
        }
        cv_work.notify_all();
        for (std::thread & t : workers) {
            if (t.joinable()) {
                t.join();
            }
        }
        workers.clear();
        jobs.clear();
    }

    // n_workers is lane_count-1: the calling thread always runs one lane itself.
    void ensure(size_t n_workers) {
        if (workers.size() == n_workers) {
            return;
        }
        shutdown();
        if (n_workers == 0) {
            return;
        }
        jobs.assign(n_workers, job{});
        stop.store(false, std::memory_order_relaxed);
        generation.store(0, std::memory_order_relaxed);
        remaining.store(0, std::memory_order_relaxed);
        workers.reserve(n_workers);
        for (size_t w = 0; w < n_workers; w++) {
            workers.emplace_back([this, w]() {
                uint64_t seen = 0;
                while (true) {
                    // Short spin first: if the main thread is already publishing, this
                    // catches it without paying a futex round trip.
                    uint64_t gen = generation.load(std::memory_order_acquire);
                    for (int s = 0; gen == seen && s < spin_iters; s++) {
                        gen = generation.load(std::memory_order_acquire);
                    }
                    if (gen == seen) {
                        std::unique_lock<std::mutex> lk(mtx);
                        cv_work.wait(lk, [&] {
                            return generation.load(std::memory_order_acquire) != seen;
                        });
                        gen = generation.load(std::memory_order_acquire);
                    }
                    seen = gen;
                    if (stop.load(std::memory_order_acquire)) {
                        return;
                    }
                    job & jb = jobs[w];
                    if (jb.cgraph != nullptr) {
                        jb.status = ggml_backend_graph_compute_async(jb.backend, jb.cgraph);
                    }
                    if (remaining.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                        std::lock_guard<std::mutex> lk(mtx);
                        cv_done.notify_one();
                    }
                }
            });
        }
    }

    // Publish one job per worker and release them. Every worker decrements `remaining`
    // exactly once per round, including workers left with a null cgraph, so the join below
    // is balanced regardless of how many lanes were actually filled.
    void dispatch_async() {
        {
            std::lock_guard<std::mutex> lk(mtx);
            remaining.store((uint32_t) workers.size(), std::memory_order_release);
            generation.fetch_add(1, std::memory_order_release);
        }
        cv_work.notify_all();
    }

    ggml_status join() {
        uint32_t left = remaining.load(std::memory_order_acquire);
        for (int s = 0; left != 0 && s < spin_iters; s++) {
            left = remaining.load(std::memory_order_acquire);
        }
        if (left != 0) {
            std::unique_lock<std::mutex> lk(mtx);
            cv_done.wait(lk, [&] {
                return remaining.load(std::memory_order_acquire) == 0;
            });
        }
        ggml_status ret = GGML_STATUS_SUCCESS;
        for (job & jb : jobs) {
            if (jb.cgraph != nullptr && jb.status != GGML_STATUS_SUCCESS) {
                ret = jb.status;
            }
            jb.cgraph = nullptr;
            jb.status = GGML_STATUS_SUCCESS;
        }
        return ret;
    }
};

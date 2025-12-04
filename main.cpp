#include <iostream>
#include <vector>
#include <cmath>
#include <thread>
#include <chrono>
#include <functional>
#include <omp.h>

using namespace std;

inline double apply_sin_iters(double x, int iters) {  // NEW
    double v = x;
    for (int k = 0; k < iters; ++k) {
        v = sin(v);
    }
    return v;
}

// =========================================================
// Sequential reference implementation
// =========================================================
void sequential_sin_transform(vector<double>& a, int num_iters) {  // CHANGED
    for (size_t i = 0; i < a.size(); i++)
        a[i] = apply_sin_iters(a[i], num_iters);
}

// =========================================================
// Manual threading: static chunk distribution (std::thread)
// =========================================================
void worker_thread(vector<double>& a, size_t begin, size_t end, int num_iters) {  // CHANGED
    for (size_t i = begin; i < end; i++)
        a[i] = apply_sin_iters(a[i], num_iters);
}

void parallel_sin_transform(vector<double>& a, int num_threads, int num_iters) {  // CHANGED
    vector<thread> threads;
    threads.reserve(num_threads);

    size_t n = a.size();
    size_t chunk = n / num_threads;

    for (int t = 0; t < num_threads; t++) {
        size_t start = static_cast<size_t>(t) * chunk;
        size_t end = (t == num_threads - 1) ? n : start + chunk;
        threads.emplace_back(worker_thread, ref(a), start, end, num_iters);
    }

    for (auto& th : threads)
        th.join();
}

// =========================================================
// OpenMP version
// =========================================================
void parallel_sin_transform_omp(vector<double>& a, int num_threads, int num_iters) {  // CHANGED
    omp_set_num_threads(num_threads);

#pragma omp parallel for schedule(static)
    for (int i = 0; i < static_cast<int>(a.size()); i++) {
        a[i] = apply_sin_iters(a[i], num_iters);
    }
}

// =========================================================
// Compare arrays with tolerance
// =========================================================
bool compare_vectors(const vector<double>& a, const vector<double>& b, double tol = 1e-6) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); i++) {
        if (fabs(a[i] - b[i]) > tol)
            return false;
    }
    return true;
}

// =========================================================
// Timing helper
// =========================================================
double time_ms(const std::function<void()>& fn) {
    auto start = chrono::high_resolution_clock::now();
    fn();
    auto end = chrono::high_resolution_clock::now();
    return chrono::duration<double, milli>(end - start).count();
}

// =========================================================
// MAIN
// =========================================================
int main(int argc, char** argv) {
    // Default parameters
    size_t N = 10000000;   // 10M elements
    int thread_arg = -1;   // if set, use only this thread count
    int num_sin_iters = 1; // NEW: number of sin iterations per element

    if (argc >= 2) {
        N = static_cast<size_t>(_strtoui64(argv[1], nullptr, 10)); // Windows-safe
    }
    if (argc >= 3) {
        thread_arg = atoi(argv[2]);
    }
    if (argc >= 4) {               // NEW: 3rd CLI argument
        num_sin_iters = atoi(argv[3]);
        if (num_sin_iters < 1)     // basic safety
            num_sin_iters = 1;
    }

    vector<int> thread_counts = { 1, 2, 4, 8, 16};
    if (thread_arg > 0) {
        thread_counts = { thread_arg };
    }

    // Optional: show configuration in console
    cerr << "Array size N = " << N
        << ", sin iterations = " << num_sin_iters << "\n";

    cout << "Threads,Approach,Time_ms\n";

    for (int T : thread_counts) {
        // Prepare base data
        vector<double> base(N);
        for (size_t i = 0; i < N; i++)
            base[i] = static_cast<double>(i) * 0.001;

        // Sequential
        vector<double> seq = base;
        double t_seq = time_ms([&]() {
            sequential_sin_transform(seq, num_sin_iters);  // CHANGED
            });
        cout << T << ",sequential," << t_seq << "\n";

        // std::thread parallel
        vector<double> thr = base;
        double t_thr = time_ms([&]() {
            parallel_sin_transform(thr, T, num_sin_iters);  // CHANGED
            });

        bool ok_thr = compare_vectors(seq, thr);
        if (!ok_thr)
            cerr << "ERROR: std::thread result mismatch!\n";

        cout << T << ",std::thread," << t_thr << "\n";

        // OpenMP parallel
        vector<double> omp_vec = base;
        double t_omp = time_ms([&]() {
            parallel_sin_transform_omp(omp_vec, T, num_sin_iters);  // CHANGED
            });

        bool ok_omp = compare_vectors(seq, omp_vec);
        if (!ok_omp)
            cerr << "ERROR: OpenMP result mismatch!\n";

        cout << T << ",OpenMP," << t_omp << "\n";
    }

    return 0;
}

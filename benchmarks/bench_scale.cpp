// bench_scale.cpp
// Scaled benchmark for VectorDB: recall@K and latency vs efSearch, compared with exact scan.
//
// Usage:
//   ./bench_scale sift_base.fvecs sift_query.fvecs <N> <Q> <K> [M] [efConstruction]
//   e.g. ./bench_scale sift/sift_base.fvecs sift/sift_query.fvecs 100000 1000 10
//
// Uses only: VectorDB(dim, M, efConstruction), insert(id, vec), search(query, k, efSearch).

#include "VectorDB.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <unordered_set>
#include <vector>

using Clock = std::chrono::steady_clock;
using Vec = std::vector<double>;

static double secs(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double>(b - a).count();
}

// .fvecs format: repeated records of [int32 dim][dim x float32]
static std::vector<Vec> read_fvecs(const std::string& path, size_t max_n) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        std::cerr << "Cannot open " << path << "\n";
        std::exit(1);
    }
    std::vector<Vec> out;
    int32_t d = 0;
    while (out.size() < max_n && in.read(reinterpret_cast<char*>(&d), sizeof(d))) {
        std::vector<float> buf(d);
        in.read(reinterpret_cast<char*>(buf.data()), d * sizeof(float));
        out.emplace_back(buf.begin(), buf.end());
    }
    return out;
}

static double l2sq(const Vec& a, const Vec& b) {
    double s = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        double diff = a[i] - b[i];
        s += diff * diff;
    }
    return s;
}

// Exact top-k ids by linear scan (ground truth + brute-force timing baseline).
static std::vector<int> exact_topk(const std::vector<Vec>& base, const Vec& q, size_t k) {
    std::vector<std::pair<double, int>> d;
    d.reserve(base.size());
    for (size_t i = 0; i < base.size(); ++i) d.emplace_back(l2sq(base[i], q), (int)i);
    std::partial_sort(d.begin(), d.begin() + k, d.end());
    std::vector<int> ids(k);
    for (size_t i = 0; i < k; ++i) ids[i] = d[i].second;
    return ids;
}

int main(int argc, char** argv) {
    if (argc < 6) {
        std::cerr << "Usage: " << argv[0] << " base.fvecs query.fvecs N Q K\n";
        return 1;
    }
    const size_t N = std::stoul(argv[3]);
    const size_t Q = std::stoul(argv[4]);
    const size_t K = std::stoul(argv[5]);
    const size_t M = argc > 6 ? std::stoul(argv[6]) : 16;
    const size_t efC = argc > 7 ? std::stoul(argv[7]) : 200;

    auto base = read_fvecs(argv[1], N);
    auto queries = read_fvecs(argv[2], Q);
    if (base.empty() || queries.empty()) {
        std::cerr << "Empty dataset\n";
        return 1;
    }
    const size_t dim = base[0].size();
    std::cout << "Loaded N=" << base.size() << " Q=" << queries.size() << " dim=" << dim
              << " K=" << K << "\n";

    // ---- Exact baseline: ground truth + average brute-force latency ----
    std::vector<std::vector<int>> truth(queries.size());
    auto t0 = Clock::now();
    for (size_t i = 0; i < queries.size(); ++i) truth[i] = exact_topk(base, queries[i], K);
    auto t1 = Clock::now();
    double brute_us = secs(t0, t1) / queries.size() * 1e6;
    std::cout << "Exact scan: " << std::fixed << std::setprecision(1) << brute_us
              << " us/query (single thread)\n";

    // ---- Build index ----
    vectordb::VectorDB db(dim, M, efC);
    std::cout << "M=" << M << " efConstruction=" << efC << "\n";
    auto b0 = Clock::now();
    for (size_t i = 0; i < base.size(); ++i) {
        db.insert((int)i, base[i]);
    }
    auto b1 = Clock::now();
    std::cout << "HNSW build: " << std::setprecision(2) << secs(b0, b1) << " s\n\n";

    // ---- Sweep efSearch ----
    std::vector<int> efs = {10, 20, 50, 100, 200, 400};
    std::cout << std::left << std::setw(10) << "efSearch" << std::setw(12) << "recall@K"
              << std::setw(14) << "us/query" << std::setw(12) << "QPS"
              << "speedup_vs_exact\n";

    std::ofstream csv("bench_results.csv");
    csv << "N,dim,K,efSearch,recall,us_per_query,qps,speedup_vs_exact\n";

    for (int ef : efs) {
        if ((size_t)ef < K) continue;  // efSearch should be >= K
        size_t hits = 0;
        auto s0 = Clock::now();
        for (size_t i = 0; i < queries.size(); ++i) {
            auto res = db.search(queries[i], (int)K, ef);
            std::unordered_set<int> truth_set(truth[i].begin(), truth[i].end());
            for (auto& r : res)
                if (truth_set.count((int)r.first)) ++hits;
        }
        auto s1 = Clock::now();

        double recall = (double)hits / (double)(queries.size() * K);
        double us = secs(s0, s1) / queries.size() * 1e6;
        double qps = 1e6 / us;
        double speedup = brute_us / us;

        std::cout << std::left << std::setw(10) << ef << std::setw(12) << std::setprecision(4)
                  << recall << std::setw(14) << std::setprecision(1) << us << std::setw(12)
                  << std::setprecision(0) << qps << std::setprecision(2) << speedup << "x\n";
        csv << base.size() << "," << dim << "," << K << "," << ef << "," << recall << "," << us
            << "," << qps << "," << speedup << "\n";
    }
    std::cout << "\nWrote bench_results.csv\n";
    return 0;
}

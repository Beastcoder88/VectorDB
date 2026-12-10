#include "VectorDB.h"
#include "BruteForce.h"
#include <chrono>
#include <iostream>
#include <random>
#include <unordered_set>

int main() {
    using namespace vectordb;
    using Clock = std::chrono::steady_clock;

    constexpr int N = 3000;
    constexpr int DIM = 64;
    constexpr int K = 10;
    constexpr int QUERY_COUNT = 100;

    std::mt19937 rng(42);
    std::uniform_real_distribution<double> distribution(0.0, 1.0);

    std::vector<Record> records;
    records.reserve(N);
    for (int i = 0; i < N; ++i) {
        std::vector<double> values(DIM);
        for (double& value : values) value = distribution(rng);
        records.emplace_back(i, std::move(values));
    }

    VectorDB db(DIM, 8, 100);
    const auto buildStart = Clock::now();
    db.insertBatch(records);
    const auto buildEnd = Clock::now();

    double exactMicros = 0.0;
    double annMicros = 0.0;
    std::size_t matches = 0;

    for (int q = 0; q < QUERY_COUNT; ++q) {
        std::vector<double> query(DIM);
        for (double& value : query) value = distribution(rng);

        auto start = Clock::now();
        const auto exact = bruteForceSearch(records, query, K);
        auto end = Clock::now();
        exactMicros += std::chrono::duration<double, std::micro>(end - start).count();

        start = Clock::now();
        const auto approximate = db.search(query, K, 100);
        end = Clock::now();
        annMicros += std::chrono::duration<double, std::micro>(end - start).count();

        std::unordered_set<int> exactIds;
        for (const auto& item : exact) exactIds.insert(item.first);
        for (const auto& item : approximate)
            if (exactIds.count(item.first)) ++matches;
    }

    const double buildMs =
        std::chrono::duration<double, std::milli>(buildEnd - buildStart).count();
    const double recall = static_cast<double>(matches) /
                          static_cast<double>(QUERY_COUNT * K);

    std::cout << "Vectors: " << N << ", dimensions: " << DIM << '\n';
    std::cout << "HNSW build time: " << buildMs << " ms\n";
    std::cout << "Brute-force average query: "
              << exactMicros / QUERY_COUNT << " us\n";
    std::cout << "HNSW average query: "
              << annMicros / QUERY_COUNT << " us\n";
    std::cout << "Recall@10: " << recall * 100.0 << "%\n";
}

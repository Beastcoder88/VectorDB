#include "BruteForce.h"
#include "Distance.h"
#include <algorithm>
#include <stdexcept>

namespace vectordb {
std::vector<SearchResult> bruteForceSearch(
    const std::vector<Record>& records,
    const std::vector<double>& query,
    std::size_t k) {
    std::vector<SearchResult> results;
    if (k == 0 || records.empty()) return results;

    results.reserve(records.size());
    for (const auto& record : records) {
        results.emplace_back(record.first,
                             euclideanDistance(query, record.second));
    }

    const auto less = [](const SearchResult& a, const SearchResult& b) {
        if (a.second != b.second) return a.second < b.second;
        return a.first < b.first;
    };
    const std::size_t count = std::min(k, results.size());
    if (count < results.size()) {
        std::nth_element(results.begin(), results.begin() + count,
                         results.end(), less);
        results.resize(count);
    }
    std::sort(results.begin(), results.end(), less);
    return results;
}
}

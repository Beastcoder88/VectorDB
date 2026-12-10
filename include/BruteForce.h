#pragma once
#include <utility>
#include <vector>

namespace vectordb {
using Record = std::pair<int, std::vector<double>>;
using SearchResult = std::pair<int, double>;

std::vector<SearchResult> bruteForceSearch(
    const std::vector<Record>& records,
    const std::vector<double>& query,
    std::size_t k);
}

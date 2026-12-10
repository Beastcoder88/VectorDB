#pragma once
#include "BruteForce.h"
#include <cstddef>
#include <random>
#include <unordered_map>
#include <vector>

namespace vectordb {

// Educational, simplified HNSW-style index. It is not a drop-in replacement
// for a production HNSW implementation.
class HNSW {
public:
    HNSW(std::size_t dimension, std::size_t M = 16,
         std::size_t efConstruction = 200, unsigned seed = 42);

    void insert(int id, const std::vector<double>& values);
    void insertBatch(const std::vector<Record>& records);
    std::vector<SearchResult> search(const std::vector<double>& query,
                                     std::size_t k,
                                     std::size_t efSearch = 50) const;

    std::size_t size() const noexcept { return nodes_.size(); }
    bool contains(int id) const noexcept { return idToIndex_.count(id) != 0; }
    std::size_t dimension() const noexcept { return dimension_; }
    std::vector<Record> exportRecords() const;

private:
    struct Node {
        int id;
        std::vector<double> values;
        std::vector<std::vector<std::size_t>> links;
    };

    std::size_t dimension_;
    std::size_t M_;
    std::size_t efConstruction_;
    std::vector<Node> nodes_;
    std::unordered_map<int, std::size_t> idToIndex_;
    std::size_t entryPoint_ = 0;
    int maxLevel_ = -1;
    mutable std::mt19937 rng_;

    int randomLevel();
    void validateVector(const std::vector<double>& values) const;
    std::vector<std::size_t> searchLayer(
        const std::vector<double>& query,
        std::size_t entry,
        std::size_t ef,
        int layer) const;
    std::size_t greedySearch(const std::vector<double>& query,
                             std::size_t entry, int layer) const;
    void connect(std::size_t a, std::size_t b, int layer);
    void pruneConnections(std::size_t node, int layer);
};
}

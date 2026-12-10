#include "HNSW.h"
#include "Distance.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <queue>
#include <stdexcept>
#include <unordered_set>

namespace vectordb {
HNSW::HNSW(std::size_t dimension, std::size_t M,
           std::size_t efConstruction, unsigned seed)
    : dimension_(dimension), M_(M),
      efConstruction_(std::max(efConstruction, M)),
      rng_(seed) {
    if (dimension_ == 0) throw std::invalid_argument("Dimension must be positive");
    if (M_ < 2) throw std::invalid_argument("M must be at least 2");
}

void HNSW::validateVector(const std::vector<double>& values) const {
    if (values.size() != dimension_)
        throw std::invalid_argument("Vector dimension mismatch");
    for (double value : values) {
        if (!std::isfinite(value))
            throw std::invalid_argument("Vector contains a non-finite value");
    }
}

int HNSW::randomLevel() {
    std::uniform_real_distribution<double> distribution(
        std::numeric_limits<double>::min(), 1.0);
    const double u = distribution(rng_);
    return static_cast<int>(-std::log(u) / std::log(static_cast<double>(M_)));
}

std::size_t HNSW::greedySearch(const std::vector<double>& query,
                               std::size_t entry, int layer) const {
    std::size_t current = entry;
    double currentDistance =
        euclideanDistance(query, nodes_[current].values);
    bool changed = true;

    while (changed) {
        changed = false;
        if (static_cast<std::size_t>(layer) >= nodes_[current].links.size())
            break;
        for (std::size_t neighbor : nodes_[current].links[layer]) {
            const double d = euclideanDistance(query, nodes_[neighbor].values);
            if (d < currentDistance) {
                current = neighbor;
                currentDistance = d;
                changed = true;
            }
        }
    }
    return current;
}

std::vector<std::size_t> HNSW::searchLayer(
    const std::vector<double>& query, std::size_t entry,
    std::size_t ef, int layer) const {
    using Candidate = std::pair<double, std::size_t>;
    std::priority_queue<Candidate, std::vector<Candidate>,
                        std::greater<Candidate>> candidates;
    std::priority_queue<Candidate> best;
    std::unordered_set<std::size_t> visited;

    const double initialDistance =
        euclideanDistance(query, nodes_[entry].values);
    candidates.push({initialDistance, entry});
    best.push({initialDistance, entry});
    visited.insert(entry);

    while (!candidates.empty()) {
        const Candidate current = candidates.top();
        candidates.pop();

        if (best.size() >= ef && current.first > best.top().first)
            break;

        if (static_cast<std::size_t>(layer) >=
            nodes_[current.second].links.size()) continue;

        for (std::size_t neighbor : nodes_[current.second].links[layer]) {
            if (!visited.insert(neighbor).second) continue;

            const double d = euclideanDistance(
                query, nodes_[neighbor].values);

            if (best.size() < ef || d < best.top().first) {
                candidates.push({d, neighbor});
                best.push({d, neighbor});
                if (best.size() > ef) best.pop();
            }
        }
    }

    std::vector<Candidate> ordered;
    while (!best.empty()) {
        ordered.push_back(best.top());
        best.pop();
    }
    std::sort(ordered.begin(), ordered.end());

    std::vector<std::size_t> result;
    result.reserve(ordered.size());
    for (const auto& item : ordered) result.push_back(item.second);
    return result;
}

void HNSW::pruneConnections(std::size_t node, int layer) {
    auto& neighbors = nodes_[node].links[layer];
    const std::size_t limit = (layer == 0) ? 2 * M_ : M_;
    if (neighbors.size() <= limit) return;

    std::sort(neighbors.begin(), neighbors.end(),
        [&](std::size_t a, std::size_t b) {
            const double da = euclideanDistance(
                nodes_[node].values, nodes_[a].values);
            const double db = euclideanDistance(
                nodes_[node].values, nodes_[b].values);
            if (da != db) return da < db;
            return nodes_[a].id < nodes_[b].id;
        });

    std::vector<std::size_t> removed(
        neighbors.begin() + static_cast<std::ptrdiff_t>(limit),
        neighbors.end());
    neighbors.resize(limit);

    // Keep graph edges symmetric when pruning.
    for (std::size_t other : removed) {
        if (static_cast<std::size_t>(layer) >= nodes_[other].links.size())
            continue;
        auto& reverse = nodes_[other].links[layer];
        reverse.erase(std::remove(reverse.begin(), reverse.end(), node),
                      reverse.end());
    }
}

void HNSW::connect(std::size_t a, std::size_t b, int layer) {
    auto addUnique = [](std::vector<std::size_t>& list, std::size_t value) {
        if (std::find(list.begin(), list.end(), value) == list.end())
            list.push_back(value);
    };
    addUnique(nodes_[a].links[layer], b);
    addUnique(nodes_[b].links[layer], a);
    pruneConnections(a, layer);
    pruneConnections(b, layer);
}

void HNSW::insert(int id, const std::vector<double>& values) {
    validateVector(values);
    if (idToIndex_.count(id))
        throw std::invalid_argument("Duplicate vector ID");

    const int level = randomLevel();
    const std::size_t newIndex = nodes_.size();
    Node newNode{id, values, {}};
    newNode.links.resize(static_cast<std::size_t>(level + 1));
    nodes_.push_back(std::move(newNode));
    idToIndex_[id] = newIndex;

    if (nodes_.size() == 1) {
        entryPoint_ = newIndex;
        maxLevel_ = level;
        return;
    }

    std::size_t current = entryPoint_;
    for (int layer = maxLevel_; layer > level; --layer)
        current = greedySearch(values, current, layer);

    const int topLayer = std::min(level, maxLevel_);
    for (int layer = topLayer; layer >= 0; --layer) {
        auto candidates = searchLayer(values, current,
                                      efConstruction_, layer);
        const std::size_t limit = (layer == 0) ? 2 * M_ : M_;
        if (candidates.size() > limit) candidates.resize(limit);

        for (std::size_t neighbor : candidates)
            connect(newIndex, neighbor, layer);

        if (!candidates.empty()) current = candidates.front();
    }

    if (level > maxLevel_) {
        entryPoint_ = newIndex;
        maxLevel_ = level;
    }
}

void HNSW::insertBatch(const std::vector<Record>& records) {
    std::unordered_set<int> incoming;
    incoming.reserve(records.size());
    for (const auto& record : records) {
        validateVector(record.second);
        if (idToIndex_.count(record.first) ||
            !incoming.insert(record.first).second) {
            throw std::invalid_argument("Duplicate ID in batch or database");
        }
    }
    nodes_.reserve(nodes_.size() + records.size());
    idToIndex_.reserve(idToIndex_.size() + records.size());
    for (const auto& record : records) insert(record.first, record.second);
}

std::vector<SearchResult> HNSW::search(
    const std::vector<double>& query, std::size_t k,
    std::size_t efSearch) const {
    validateVector(query);
    std::vector<SearchResult> results;
    if (k == 0 || nodes_.empty()) return results;

    std::size_t current = entryPoint_;
    for (int layer = maxLevel_; layer > 0; --layer)
        current = greedySearch(query, current, layer);

    const std::size_t ef = std::max({efSearch, k, std::size_t(1)});
    auto candidates = searchLayer(query, current, ef, 0);
    results.reserve(std::min(k, candidates.size()));
    for (std::size_t index : candidates) {
        results.emplace_back(nodes_[index].id,
            euclideanDistance(query, nodes_[index].values));
    }
    std::sort(results.begin(), results.end(),
        [](const SearchResult& a, const SearchResult& b) {
            if (a.second != b.second) return a.second < b.second;
            return a.first < b.first;
        });
    if (results.size() > k) results.resize(k);
    return results;
}

std::vector<Record> HNSW::exportRecords() const {
    std::vector<Record> records;
    records.reserve(nodes_.size());
    for (const auto& node : nodes_)
        records.emplace_back(node.id, node.values);
    return records;
}
}

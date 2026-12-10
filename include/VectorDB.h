#pragma once
#include "HNSW.h"
#include "Storage.h"
#include <string>
#include <unordered_map>

namespace vectordb {
class VectorDB {
public:
    explicit VectorDB(std::size_t dimension, std::size_t M = 16,
                      std::size_t efConstruction = 200);

    void insert(int id, const std::vector<double>& values,
                const Metadata& metadata = {});
    void insertBatch(const std::vector<Record>& records);
    std::vector<SearchResult> search(const std::vector<double>& query,
                                     std::size_t k,
                                     std::size_t efSearch = 50) const;

    bool contains(int id) const;
    const Metadata& getMetadata(int id) const;
    std::size_t size() const noexcept;
    std::size_t dimension() const noexcept;

    void save(const std::string& filename) const;
    void load(const std::string& filename);

private:
    HNSW index_;
    std::unordered_map<int, Metadata> metadata_;
};
}

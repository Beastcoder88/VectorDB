#include "VectorDB.h"
#include <stdexcept>

namespace vectordb {
VectorDB::VectorDB(std::size_t dimension, std::size_t M,
                   std::size_t efConstruction)
    : index_(dimension, M, efConstruction) {}

void VectorDB::insert(int id, const std::vector<double>& values,
                      const Metadata& metadata) {
    index_.insert(id, values);
    if (!metadata.empty()) metadata_[id] = metadata;
}

void VectorDB::insertBatch(const std::vector<Record>& records) {
    index_.insertBatch(records);
}

std::vector<SearchResult> VectorDB::search(
    const std::vector<double>& query, std::size_t k,
    std::size_t efSearch) const {
    return index_.search(query, k, efSearch);
}

bool VectorDB::contains(int id) const {
    return index_.contains(id);
}

const Metadata& VectorDB::getMetadata(int id) const {
    const auto it = metadata_.find(id);
    if (it == metadata_.end())
        throw std::out_of_range("Metadata not found for ID");
    return it->second;
}

std::size_t VectorDB::size() const noexcept { return index_.size(); }
std::size_t VectorDB::dimension() const noexcept { return index_.dimension(); }

void VectorDB::save(const std::string& filename) const {
    Storage::save(filename, dimension(), index_.exportRecords(), metadata_);
}

void VectorDB::load(const std::string& filename) {
    LoadedDatabase loaded = Storage::load(filename);
    if (loaded.dimension != dimension())
        throw std::runtime_error("Loaded database dimension mismatch");

    HNSW replacement(dimension());
    replacement.insertBatch(loaded.records);

    // Swap only after the entire file has been validated and indexed.
    index_ = std::move(replacement);
    metadata_ = std::move(loaded.metadata);
}
}

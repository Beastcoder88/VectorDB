#pragma once
#include "BruteForce.h"
#include <string>
#include <unordered_map>
#include <vector>

namespace vectordb {
using Metadata = std::unordered_map<std::string, std::string>;

struct LoadedDatabase {
    std::size_t dimension = 0;
    std::vector<Record> records;
    std::unordered_map<int, Metadata> metadata;
};

class Storage {
public:
    static void save(const std::string& filename,
                     std::size_t dimension,
                     const std::vector<Record>& records,
                     const std::unordered_map<int, Metadata>& metadata);
    static LoadedDatabase load(const std::string& filename);
};
}

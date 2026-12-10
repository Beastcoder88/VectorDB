#include "VectorDB.h"
#include "Distance.h"
#include "BruteForce.h"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <stdexcept>

using namespace vectordb;

int main() {
    {
        const std::vector<double> a{1, 2, 3};
        const std::vector<double> b{2, 3, 4};
        assert(std::abs(euclideanDistance(a, b) - std::sqrt(3.0)) < 1e-9);
        assert(std::abs(dotProduct(a, b) - 20.0) < 1e-9);
        assert(cosineSimilarity({0, 0}, {1, 2}) == 0.0);
    }

    VectorDB db(2, 4, 30);
    db.insert(101, {1, 2}, {{"topic", "AI"}});
    db.insertBatch({{102, {2, 3}}, {103, {8, 9}}, {104, {3, 4}}});
    assert(db.size() == 4);
    assert(db.contains(101));
    assert(db.getMetadata(101).at("topic") == "AI");

    auto result = db.search({1, 2}, 2, 20);
    assert(result.size() == 2);
    assert(result.front().first == 101);
    assert(std::abs(result.front().second) < 1e-9);

    bool duplicateRejected = false;
    try { db.insert(101, {5, 5}); }
    catch (const std::invalid_argument&) { duplicateRejected = true; }
    assert(duplicateRejected);

    bool dimensionRejected = false;
    try { db.insert(105, {1, 2, 3}); }
    catch (const std::invalid_argument&) { dimensionRejected = true; }
    assert(dimensionRejected);

    const std::string filename = "vectordb_test.vdb";
    db.save(filename);
    VectorDB restored(2);
    restored.load(filename);
    assert(restored.size() == db.size());
    assert(restored.search({1, 2}, 1, 20).front().first == 101);
    assert(restored.getMetadata(101).at("topic") == "AI");
    std::remove(filename.c_str());

    bool missingFileRejected = false;
    try { restored.load("file_that_does_not_exist.vdb"); }
    catch (const std::runtime_error&) { missingFileRejected = true; }
    assert(missingFileRejected);

    std::cout << "All VectorDB tests passed.\n";
    return 0;
}

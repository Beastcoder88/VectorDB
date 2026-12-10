#include "VectorDB.h"
#include <iostream>

int main() {
    using namespace vectordb;

    VectorDB db(3, 8, 100);

    db.insert(101, {1, 2, 3}, {{"topic", "AI"}, {"source", "doc1.pdf"}});
    db.insert(102, {2, 3, 4}, {{"topic", "DBMS"}});
    db.insert(103, {8, 9, 10}, {{"topic", "Networks"}});
    db.insert(104, {1, 2, 2}, {{"topic", "AI"}});

    const auto results = db.search({1, 2, 3}, 3, 30);

    std::cout << "Nearest vectors:\n";
    for (const auto& result : results)
        std::cout << "ID: " << result.first
                  << ", distance: " << result.second << '\n';

    db.save("database.vdb");
    std::cout << "\nSaved " << db.size() << " vectors to database.vdb\n";

    VectorDB restored(3);
    restored.load("database.vdb");
    std::cout << "Restored " << restored.size() << " vectors\n";

    if (restored.contains(101))
        std::cout << "Restored metadata topic: "
                  << restored.getMetadata(101).at("topic") << '\n';

    return 0;
}

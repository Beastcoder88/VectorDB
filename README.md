# VectorDB — A Vector Database Built from Scratch in C++17

VectorDB is an educational vector database project demonstrating vector storage,
similarity metrics, nearest-neighbor retrieval, a simplified hierarchical
HNSW-style approximate-nearest-neighbor index, metadata and binary persistence.

> This is a learning and portfolio project, not a production database. Its HNSW
> implementation is simplified and does not implement every optimization or
> heuristic used by established ANN libraries.

## Features

- Store fixed-dimensional vectors with integer IDs.
- Euclidean distance, dot product and cosine similarity.
- Brute-force exact Top-K search.
- Graph-based approximate nearest-neighbor search.
- Multi-layer HNSW-style index with configurable `M` and `efConstruction`.
- Batch insertion and duplicate-ID validation.
- String metadata associated with vector IDs.
- Binary save/load with format version and basic input validation.
- CMake build, tests and benchmark executable.

## Build (Windows, Linux or macOS)

Install a C++17 compiler and CMake.

```bash
cmake -S . -B build
cmake --build build --config Release
```

Run the demo:

```bash
./build/vectordb_demo
```

On Windows with a Visual Studio generator, the executable is usually:

```powershell
.\build\Release\vectordb_demo.exe
```

Run tests:

```bash
ctest --test-dir build --output-on-failure
```

Run benchmark:

```bash
./build/vectordb_benchmark
```

## Quick example

```cpp
#include "VectorDB.h"
#include <iostream>

int main() {
    vectordb::VectorDB db(3);

    db.insert(10, {0.1, 0.2, 0.3},
              {{"category", "example"}});

    auto nearest = db.search({0.1, 0.2, 0.4}, 5, 50);
    for (const auto& item : nearest) {
        std::cout << item.first << " " << item.second << "\n";
    }

    db.save("vectors.vdb");
}
```

## Project layout

```text
include/       Public headers
src/           Implementations
examples/      Usage demo
tests/         Automated smoke and correctness tests
benchmarks/    Exact-vs-ANN benchmark
```

## HNSW parameters

- `M`: approximate maximum neighbor count per node/layer (layer zero uses `2*M`).
- `efConstruction`: candidate-list size used while inserting.
- `efSearch`: candidate-list size used during queries. Larger values often
  improve recall at the cost of query time.

The implementation uses Euclidean distance. Approximate search is not guaranteed
to return the exact nearest neighbors.

## Benchmark methodology

The benchmark generates a deterministic random dataset, builds the ANN index,
then compares its results against exact brute-force Top-K results on the same
queries. Recall@K is the fraction of exact Top-K IDs found in the ANN Top-K.

Benchmark numbers depend on compiler, optimization flags, CPU, dataset size,
vector dimension and index parameters. Run multiple dataset sizes and report
actual measurements rather than claiming a fixed speedup.

## Current limitations / future work

- HNSW construction is educational and simplified; it does not implement the
  full diversity heuristic used in canonical HNSW implementations.
- Metadata filtering is not yet integrated into ANN traversal.
- Persistence rebuilds the graph on load instead of serializing the index.
- The file format assumes 64-bit IEEE-754 doubles.
- No concurrent reads/writes, deletion, update API, quantization, SIMD or
  production-grade crash-recovery guarantees.
- Add stronger fuzz, corruption, large-scale and cross-platform tests before
  treating the storage format as robust.

## License

Licensed under the MIT License — see [LICENSE](LICENSE) for details.

## Building with CMake (Windows / MinGW)

```powershell
cmake -S . -B build -G "MinGW Makefiles" -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure

## Benchmark Results

Dataset: 3,000 vectors, 64 dimensions:

| Metric | Value |
| :--- | :--- |
| **HNSW build time** | `558.719 ms` |
| **Brute-force average query** | `130.83 us` |
| **HNSW average query** | `224.3 us` |
| **Recall@10** | `92.4%` |

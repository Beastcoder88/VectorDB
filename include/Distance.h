#pragma once
#include <vector>

namespace vectordb {
double euclideanDistance(const std::vector<double>& a,
                         const std::vector<double>& b);
double dotProduct(const std::vector<double>& a,
                  const std::vector<double>& b);
double cosineSimilarity(const std::vector<double>& a,
                        const std::vector<double>& b);
}

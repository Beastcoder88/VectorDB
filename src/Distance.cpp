#include "Distance.h"
#include <cmath>
#include <stdexcept>

namespace vectordb {
namespace {
void checkDimensions(const std::vector<double>& a,
                     const std::vector<double>& b) {
    if (a.size() != b.size()) {
        throw std::invalid_argument("Vector dimensions do not match");
    }
}
}

double euclideanDistance(const std::vector<double>& a,
                         const std::vector<double>& b) {
    checkDimensions(a, b);
    double sum = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double diff = a[i] - b[i];
        sum += diff * diff;
    }
    return std::sqrt(sum);
}

double dotProduct(const std::vector<double>& a,
                  const std::vector<double>& b) {
    checkDimensions(a, b);
    double sum = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

double cosineSimilarity(const std::vector<double>& a,
                        const std::vector<double>& b) {
    checkDimensions(a, b);
    const double dot = dotProduct(a, b);
    double normA = 0.0, normB = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        normA += a[i] * a[i];
        normB += b[i] * b[i];
    }
    if (normA == 0.0 || normB == 0.0) return 0.0;
    return dot / (std::sqrt(normA) * std::sqrt(normB));
}
}

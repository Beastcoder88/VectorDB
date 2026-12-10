#include "Storage.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace vectordb {
namespace {

constexpr char kMagic[4] = {'V', 'D', 'B', '2'};
constexpr std::uint32_t kFormatVersion = 1;
constexpr std::size_t kMaxDimension = 100'000;
constexpr std::size_t kMaxRecords = 10'000'000;
constexpr std::uint32_t kMaxStringLength = 1'000'000;

template <typename T>
void writeLE(std::ostream& out, T value) {
    static_assert(std::is_integral<T>::value, "writeLE requires an integral type");
    using UnsignedT = typename std::make_unsigned<T>::type;
    const auto uval = static_cast<UnsignedT>(value);

    char buf[sizeof(T)];
    for (std::size_t i = 0; i < sizeof(T); ++i) {
        buf[i] = static_cast<char>((uval >> (i * 8)) & 0xFFu);
    }
    out.write(buf, static_cast<std::streamsize>(sizeof(T)));
    if (!out) {
        throw std::runtime_error("Failed writing integer to stream");
    }
}

template <typename T>
T readLE(std::istream& in) {
    static_assert(std::is_integral<T>::value, "readLE requires an integral type");
    using UnsignedT = typename std::make_unsigned<T>::type;

    char buf[sizeof(T)];
    in.read(buf, static_cast<std::streamsize>(sizeof(T)));
    if (!in) {
        throw std::runtime_error("Unexpected end of stream while reading integer");
    }

    UnsignedT uval = 0;
    for (std::size_t i = 0; i < sizeof(T); ++i) {
        const auto byte = static_cast<UnsignedT>(static_cast<unsigned char>(buf[i]));
        uval |= (byte << (i * 8));
    }
    return static_cast<T>(uval);
}

void writeDoubleLE(std::ostream& out, double value) {
    static_assert(sizeof(double) == sizeof(std::uint64_t), "Expected 64-bit double");
    std::uint64_t bits = 0;
    std::memcpy(&bits, &value, sizeof(double));
    writeLE<std::uint64_t>(out, bits);
}

double readDoubleLE(std::istream& in) {
    static_assert(sizeof(double) == sizeof(std::uint64_t), "Expected 64-bit double");
    const std::uint64_t bits = readLE<std::uint64_t>(in);
    double value = 0.0;
    std::memcpy(&value, &bits, sizeof(double));
    return value;
}

void writeString(std::ostream& out, const std::string& value) {
    if (value.size() > kMaxStringLength) {
        throw std::runtime_error("String exceeds maximum allowed length");
    }
    writeLE<std::uint32_t>(out, static_cast<std::uint32_t>(value.size()));
    if (!value.empty()) {
        out.write(value.data(), static_cast<std::streamsize>(value.size()));
        if (!out) {
            throw std::runtime_error("Failed writing string payload");
        }
    }
}

std::string readString(std::istream& in) {
    const auto length = readLE<std::uint32_t>(in);
    if (length > kMaxStringLength) {
        throw std::runtime_error("Invalid metadata length");
    }

    std::string value(length, '\0');
    if (length > 0) {
        in.read(&value[0], static_cast<std::streamsize>(length));
        if (!in) {
            throw std::runtime_error("Truncated metadata string");
        }
    }
    return value;
}

std::uint64_t getStreamRemainingBytes(std::istream& in) {
    const auto current = in.tellg();
    if (current < 0) {
        return std::numeric_limits<std::uint64_t>::max();
    }
    in.seekg(0, std::ios::end);
    const auto endPos = in.tellg();
    in.seekg(current, std::ios::beg);
    if (endPos < current || !in) {
        return 0;
    }
    return static_cast<std::uint64_t>(endPos - current);
}

}  // namespace

void Storage::save(const std::string& filename,
                   std::size_t dimension,
                   const std::vector<Record>& records,
                   const std::unordered_map<int, Metadata>& metadata) {
    if (dimension == 0 || dimension > kMaxDimension) {
        throw std::invalid_argument("Invalid dimension");
    }
    if (records.size() > kMaxRecords) {
        throw std::invalid_argument("Too many records");
    }
    if (dimension > static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max())) {
        throw std::invalid_argument("Dimension exceeds uint32_t range");
    }

    const std::string temporary = filename + ".tmp";

    try {
        {
            std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
            if (!out) {
                throw std::runtime_error("Cannot open temporary database file");
            }

            out.write(kMagic, sizeof(kMagic));
            if (!out) {
                throw std::runtime_error("Failed writing VDB2 magic header");
            }

            writeLE<std::uint32_t>(out, kFormatVersion);
            writeLE<std::uint32_t>(out, static_cast<std::uint32_t>(dimension));
            writeLE<std::uint64_t>(out, static_cast<std::uint64_t>(records.size()));

            for (const auto& record : records) {
                if (record.second.size() != dimension) {
                    throw std::invalid_argument("Record vector size does not match dimension");
                }
                writeLE<std::int32_t>(out, record.first);
                for (double component : record.second) {
                    writeDoubleLE(out, component);
                }
            }

            writeLE<std::uint64_t>(out, static_cast<std::uint64_t>(metadata.size()));
            for (const auto& entry : metadata) {
                writeLE<std::int32_t>(out, entry.first);
                writeLE<std::uint64_t>(out, static_cast<std::uint64_t>(entry.second.size()));
                for (const auto& kv : entry.second) {
                    writeString(out, kv.first);
                    writeString(out, kv.second);
                }
            }

            out.flush();
            if (!out) {
                throw std::runtime_error("Failed writing database contents");
            }
        }

#ifdef _WIN32
        std::remove(filename.c_str());
#endif
        if (std::rename(temporary.c_str(), filename.c_str()) != 0) {
            throw std::runtime_error("Failed moving temporary file into place");
        }
    } catch (...) {
        std::remove(temporary.c_str());
        throw;
    }
}

LoadedDatabase Storage::load(const std::string& filename) {
    std::ifstream in(filename, std::ios::binary);
    if (!in) {
        throw std::runtime_error("Cannot open database file");
    }

    char magic[4];
    in.read(magic, sizeof(magic));
    if (!in) {
        throw std::runtime_error("Truncated file header");
    }
    for (std::size_t i = 0; i < sizeof(magic); ++i) {
        if (magic[i] != kMagic[i]) {
            throw std::runtime_error("Invalid VDB2 file magic header");
        }
    }

    const auto version = readLE<std::uint32_t>(in);
    if (version != kFormatVersion) {
        throw std::runtime_error("Unsupported VDB2 format version");
    }

    const auto dim32 = readLE<std::uint32_t>(in);
    const auto count64 = readLE<std::uint64_t>(in);
    if (dim32 == 0 || static_cast<std::size_t>(dim32) > kMaxDimension) {
        throw std::runtime_error("Invalid dimension in file header");
    }
    if (static_cast<std::size_t>(count64) > kMaxRecords) {
        throw std::runtime_error("Invalid record count in file header");
    }

    const std::size_t loadedDim = static_cast<std::size_t>(dim32);
    const std::size_t recordCount = static_cast<std::size_t>(count64);

    const std::uint64_t bytesPerRecord =
        sizeof(std::int32_t) + static_cast<std::uint64_t>(loadedDim) * sizeof(double);
    const std::uint64_t remaining = getStreamRemainingBytes(in);
    if (recordCount > 0 && bytesPerRecord > 0 && remaining / bytesPerRecord < recordCount) {
        throw std::runtime_error("File is smaller than declared record count");
    }

    LoadedDatabase result;
    result.dimension = loadedDim;
    result.records.reserve(recordCount);

    for (std::size_t i = 0; i < recordCount; ++i) {
        const int id = readLE<std::int32_t>(in);
        std::vector<double> vec(loadedDim);
        for (std::size_t d = 0; d < loadedDim; ++d) {
            vec[d] = readDoubleLE(in);
        }
        result.records.emplace_back(id, std::move(vec));
    }

    const auto metaCount64 = readLE<std::uint64_t>(in);
    if (static_cast<std::size_t>(metaCount64) > kMaxRecords) {
        throw std::runtime_error("Invalid metadata entry count in file");
    }

    for (std::size_t i = 0; i < static_cast<std::size_t>(metaCount64); ++i) {
        const int id = readLE<std::int32_t>(in);
        const auto pairCount64 = readLE<std::uint64_t>(in);
        if (pairCount64 > kMaxStringLength) {
            throw std::runtime_error("Invalid metadata key-value count");
        }

        Metadata fields;
        for (std::size_t j = 0; j < static_cast<std::size_t>(pairCount64); ++j) {
            std::string key = readString(in);
            std::string val = readString(in);
            fields.emplace(std::move(key), std::move(val));
        }

        const auto inserted = result.metadata.emplace(id, std::move(fields));
        if (!inserted.second) {
            throw std::runtime_error("Duplicate metadata ID in database file");
        }
    }

    return result;
}

}  // namespace vectordb
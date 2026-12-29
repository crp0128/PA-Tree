#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <unordered_map>

namespace {
using Gram = std::array<std::int32_t, 4>;
constexpr int kChoices = 16;
constexpr int kHistoryFeatures = 6;

struct GramHash {
    std::size_t operator()(const Gram& row) const noexcept {
        std::uint64_t value = 14695981039346656037ULL;
        for (auto token : row) {
            value ^= static_cast<std::uint32_t>(token);
            value *= 1099511628211ULL;
        }
        return value;
    }
};

using Counts = std::unordered_map<Gram, int, GramHash>;

Gram gram_at(const std::int32_t* source, int count) {
    Gram key{-1, -1, -1, -1};
    std::copy_n(source, count, key.begin());
    return key;
}

int frequency(const Counts& counts, const Gram& gram) {
    const auto item = counts.find(gram);
    return item == counts.end() ? 0 : item->second;
}
}

extern "C" void cdf_history_features(
    const std::int32_t* recent, int recent_count, const std::int32_t* parents,
    const std::int32_t* depths, int parent_count, int width, const std::int32_t* lattice,
    float* output) {
    std::array<Counts, 4> frequencies;
    std::array<float, 97> penalties{};
    for (int i = 1; i <= recent_count; ++i) {
        penalties[i] = static_cast<float>(std::log1p(static_cast<double>(i)));
    }
    for (int n = 1; n <= 4; ++n) {
        auto& values = frequencies[n - 1];
        values.reserve(recent_count);
        for (int i = 0; i + n <= recent_count; ++i) {
            ++values[gram_at(recent + i, n)];
        }
    }

    for (int row = 0; row < parent_count; ++row) {
        const int depth = depths[row];
        const auto* parent = parents + row * width;
        const auto* choices = lattice + depth * kChoices;
        const auto last = depth ? parent[depth - 1] : recent[recent_count - 1];
        std::array<Gram, 3> contexts;
        std::array<int, 3> lengths{};
        for (int n = 2; n <= 4; ++n) {
            auto& context = contexts[n - 2];
            context.fill(-1);
            auto& suffix_size = lengths[n - 2];
            suffix_size = std::min(n - 1, recent_count + depth);
            for (int i = 0; i < suffix_size; ++i) {
                const int index = recent_count + depth - suffix_size + i;
                context[i] = index < recent_count ? recent[index] : parent[index - recent_count];
            }
        }
        for (int i = 0; i < kChoices; ++i) {
            const auto candidate = choices[i];
            auto* features = output + (row * kChoices + i) * kHistoryFeatures;
            features[0] = penalties[frequency(frequencies[0], Gram{candidate, -1, -1, -1})];
            features[1] = static_cast<float>(candidate == last);
            features[2] = static_cast<float>(std::find(parent, parent + depth, candidate) != parent + depth);
            for (int n = 2; n <= 4; ++n) {
                auto& context = contexts[n - 2];
                const int suffix_size = lengths[n - 2];
                context[suffix_size] = candidate;
                features[n + 1] = penalties[frequency(frequencies[n - 1], context)];
            }
        }
    }
}

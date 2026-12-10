#include "kernel.hpp"
#include <cmath>
#include <limits>
#include <stdexcept>

namespace adc013 {
std::vector<std::uint8_t> encode(std::span<const std::int8_t> values, unsigned bits) {
    if (bits < 2 || bits > 8 || values.size() > std::numeric_limits<std::size_t>::max() / bits)
        throw std::invalid_argument("unsupported bit width or count");
    const std::size_t packed_bytes = (values.size() / 8) * bits +
        ((values.size() % 8) * bits + 7) / 8;
    std::vector<std::uint8_t> out(packed_bytes, 0);
    const int minimum = -(1 << (bits - 1));
    const int maximum = (1 << (bits - 1)) - 1;
    const unsigned mask = (1u << bits) - 1;
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (values[i] < minimum || values[i] > maximum) throw std::invalid_argument("signed bit range");
        const std::size_t bit = i * bits;
        const unsigned raw = static_cast<unsigned>(values[i]) & mask;
        out[bit / 8] |= static_cast<std::uint8_t>(raw << (bit % 8));
        if (bit % 8 + bits > 8)
            out[bit / 8 + 1] |= static_cast<std::uint8_t>(raw >> (8 - bit % 8));
    }
    return out;
}

void validate(std::span<const std::uint8_t> packed, std::size_t count,
              std::span<const float> scales, std::size_t group_size, unsigned bits) {
    if (bits < 2 || bits > 8 || !group_size ||
        count > std::numeric_limits<std::size_t>::max() / bits ||
        packed.size() > std::numeric_limits<std::size_t>::max() / 8 ||
        count * bits > packed.size() * 8 ||
        scales.size() < count / group_size + (count % group_size != 0))
        throw std::invalid_argument("invalid packed count or groups");
    for (float scale : scales) if (!std::isfinite(scale)) throw std::invalid_argument("nonfinite scale");
}

float scaled(int value, float scale) {
    const float result = static_cast<float>(value) * scale;
    if (!std::isfinite(result)) throw std::overflow_error("nonfinite decoded weight");
    return result;
}
}

#include "kernel.hpp"

namespace adc013 {
std::vector<float> scalar(std::span<const std::uint8_t> packed, std::size_t count,
                          std::span<const float> scales, std::size_t group_size, unsigned bits) {
    validate(packed, count, scales, group_size, bits);
    std::vector<float> out(count);
    for (std::size_t i = 0; i < count; ++i) {
        const std::size_t bit = i * bits;
        unsigned raw = packed[bit / 8] >> (bit % 8);
        if (bit % 8 + bits > 8) raw |= static_cast<unsigned>(packed[bit / 8 + 1]) << (8 - bit % 8);
        raw &= (1u << bits) - 1;
        const int signed_value = raw < (1u << (bits - 1))
            ? static_cast<int>(raw) : static_cast<int>(raw) - (1 << bits);
        out[i] = scaled(signed_value, scales[i / group_size]);
    }
    return out;
}
}

#include "kernel.hpp"
#include <algorithm>
#include <bit>
#include <cstring>

namespace adc013 {
namespace {
std::uint64_t load_word(std::span<const std::uint8_t> packed, std::size_t offset) {
    std::uint64_t word = 0;
    if (offset >= packed.size()) return word;
    const std::size_t available = std::min<std::size_t>(8, packed.size() - offset);
    if (available == 8 && std::endian::native == std::endian::little) {
        std::memcpy(&word, packed.data() + offset, 8);
        return word;
    }
    for (std::size_t byte = 0; byte < available; ++byte)
        word |= static_cast<std::uint64_t>(packed[offset + byte]) << (byte * 8);
    return word;
}
}

std::vector<float> bulk(std::span<const std::uint8_t> packed, std::size_t count,
                        std::span<const float> scales, std::size_t group_size, unsigned bits) {
    validate(packed, count, scales, group_size, bits);
    std::vector<float> out(count);
    if (bits != 4) {
        const std::uint64_t mask = (std::uint64_t{1} << bits) - 1;
        std::size_t cached_word = static_cast<std::size_t>(-1);
        std::uint64_t low = 0;
        std::uint64_t high = 0;
        for (std::size_t index = 0; index < count; ++index) {
            const std::size_t bit = index * bits;
            const std::size_t word = bit / 64;
            if (word != cached_word) {
                cached_word = word;
                low = load_word(packed, word * 8);
                high = load_word(packed, word * 8 + 8);
            }
            const unsigned shift = static_cast<unsigned>(bit % 64);
            const std::uint64_t code = ((low >> shift) |
                (shift + bits > 64 ? high << (64 - shift) : 0)) & mask;
            const int value = (code & (std::uint64_t{1} << (bits - 1)))
                ? static_cast<int>(code) - (1 << bits) : static_cast<int>(code);
            out[index] = scaled(value, scales[index / group_size]);
        }
        return out;
    }
    for (std::size_t byte = 0; byte < (count + 1) / 2; ++byte) {
        const std::uint8_t both = packed[byte];
        const int low = both & 15;
        const std::size_t index = byte * 2;
        out[index] = scaled(low < 8 ? low : low - 16, scales[index / group_size]);
        if (index + 1 < count) {
            const int high = both >> 4;
            out[index + 1] = scaled(high < 8 ? high : high - 16, scales[(index + 1) / group_size]);
        }
    }
    return out;
}
}

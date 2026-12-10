#include "kernel.hpp"
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace adc013 {
std::vector<float> vectorized(std::span<const std::uint8_t> packed, std::size_t count,
                              std::span<const float> scales, std::size_t group_size, unsigned bits) {
    if (bits != 4) return scalar(packed, count, scales, group_size, bits);
    validate(packed, count, scales, group_size, bits);
#if defined(__aarch64__)
    std::vector<float> out(count);
    std::size_t i = 0;
    for (; i + 32 <= count; i += 32) {
        const uint8x16_t bytes = vld1q_u8(packed.data() + i / 2);
        const uint8x16_t low = vandq_u8(bytes, vdupq_n_u8(15));
        const uint8x16_t high = vshrq_n_u8(bytes, 4);
        const int8x16_t lo = vsubq_s8(vreinterpretq_s8_u8(low),
            vandq_s8(vreinterpretq_s8_u8(vcgtq_u8(low, vdupq_n_u8(7))), vdupq_n_s8(16)));
        const int8x16_t hi = vsubq_s8(vreinterpretq_s8_u8(high),
            vandq_s8(vreinterpretq_s8_u8(vcgtq_u8(high, vdupq_n_u8(7))), vdupq_n_s8(16)));
        std::int8_t decoded[32];
        vst1q_s8(decoded, vzip1q_s8(lo, hi));
        vst1q_s8(decoded + 16, vzip2q_s8(lo, hi));
        for (std::size_t j = 0; j < 32; ++j)
            out[i + j] = scaled(decoded[j], scales[(i + j) / group_size]);
    }
    for (; i < count; ++i) {
        const int nibble = (packed[i / 2] >> ((i & 1) * 4)) & 15;
        out[i] = scaled(nibble < 8 ? nibble : nibble - 16, scales[i / group_size]);
    }
    return out;
#else
    return bulk(packed, count, scales, group_size, bits);
#endif
}
}

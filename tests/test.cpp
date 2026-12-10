#include "kernel.hpp"
#include "consumer.hpp"
#include "service.hpp"
#include <cassert>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

int main() {
    for (unsigned bits : {3u, 4u, 5u}) {
      for (std::size_t count = 0; count <= 129; ++count) {
        std::vector<std::int8_t> values(count);
        const int range = 1 << bits;
        for (std::size_t i = 0; i < count; ++i)
            values[i] = static_cast<std::int8_t>((i * 7) % range - range / 2);
        auto bytes = adc013::encode(values, bits);
        for (std::size_t prefix : {0u, 1u, 3u}) {
            std::vector<std::uint8_t> unaligned(prefix, 0);
            unaligned.insert(unaligned.end(), bytes.begin(), bytes.end());
            const auto input = std::span<const std::uint8_t>(unaligned).subspan(prefix);
            for (std::size_t group : {1u, 7u, 32u}) {
                std::vector<float> scales(count / group + (count % group != 0), 0.25f);
                const auto ref = adc013::scalar(input, count, scales, group, bits);
                const auto bulk = adc013::bulk(input, count, scales, group, bits);
                const auto simd = adc013::vectorized(input, count, scales, group, bits);
                assert(ref == bulk && ref == simd);
                for (std::size_t i = 0; i < count; ++i)
                    assert(std::abs(ref[i] - values[i] * 0.25f) < 1e-6f);
            }
        }
      }
    }
    assert((21 * 3) % 64 == 63 && (12 * 5) % 64 == 60);
    bool rejected = false;
    try { adc013::scalar({}, 1, { }, 1); }
    catch (const std::invalid_argument&) { rejected = true; }
    assert(rejected);
    rejected = false;
    try {
        const auto packed = adc013::encode(std::vector<std::int8_t>{7});
        adc013::scalar(packed, 1, std::vector<float>{std::numeric_limits<float>::max()}, 1);
    } catch (const std::overflow_error&) { rejected = true; }
    assert(rejected);
    for (unsigned bits : {3u, 4u, 5u}) {
        constexpr std::size_t rows = 7;
        constexpr std::size_t cols = 13;
        std::vector<std::int8_t> layer_weights(rows * cols);
        const int range = 1 << bits;
        for (std::size_t i = 0; i < layer_weights.size(); ++i)
            layer_weights[i] = static_cast<std::int8_t>((i * 5) % range - range / 2);
        auto encoded = adc013::encode(layer_weights, bits);
        std::vector<std::uint8_t> storage{0xff};
        storage.insert(storage.end(), encoded.begin(), encoded.end());
        std::vector<float> layer_scales((rows * cols + 6) / 7, 0.125f);
        std::vector<float> input(cols);
        for (std::size_t col = 0; col < cols; ++col)
            input[col] = static_cast<float>(static_cast<int>(col % 5) - 2);
        const auto packed_view = std::span<const std::uint8_t>(storage).subspan(1);
        assert(adc013::matvec_reference(packed_view, rows, cols, layer_scales, 7, input, bits) ==
               adc013::matvec_streaming(packed_view, rows, cols, layer_scales, 7, input, bits));
        const std::vector<std::vector<float>> requests{input, input};
        const auto batch = adc013::batch_inference(packed_view, rows, cols,
                                                    layer_scales, 7, requests, bits);
        assert(batch.size() == requests.size());
        for (const auto& output : batch)
            assert(output == adc013::matvec_reference(packed_view, rows, cols,
                                                       layer_scales, 7, input, bits));
        adc013::LayerService service(encoded, rows, cols, layer_scales, 7, bits);
        auto first = service.submit(input);
        auto second = service.submit(input);
        const auto expected = adc013::matvec_reference(encoded, rows, cols,
                                                        layer_scales, 7, input, bits);
        assert(first.get() == expected && second.get() == expected);
        std::future<std::vector<float>> after_owner;
        {
            adc013::LayerService short_lived(encoded, rows, cols, layer_scales, 7, bits);
            after_owner = short_lived.submit(input);
        }
        assert(after_owner.get() == expected);
    }
    rejected = false;
    try { adc013::matvec_streaming({}, 2, 3, {}, 7, std::vector<float>{1, 2}, 3); }
    catch (const std::invalid_argument&) { rejected = true; }
    assert(rejected);
    std::cout << "3/4/5-bit boundary matrix: 3510 cases passed, including cross-word values\n";
}

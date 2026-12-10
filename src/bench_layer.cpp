#include "consumer.hpp"
#include "kernel.hpp"
#include <algorithm>
#include <chrono>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <vector>

int main() {
    using LayerFn = std::vector<float> (*)(std::span<const std::uint8_t>, std::size_t,
                                           std::size_t, std::span<const float>,
                                           std::size_t, std::span<const float>, unsigned);
    constexpr std::size_t rows = 512;
    constexpr std::size_t cols = 1024;
    constexpr std::size_t count = rows * cols;
    std::vector<float> input(cols);
    for (std::size_t i = 0; i < cols; ++i) input[i] = static_cast<float>(i % 9) * 0.125f;
    std::vector<float> scales(count / 64, 0.25f);
    for (unsigned bits : {3u, 4u, 5u}) {
        std::vector<std::int8_t> values(count);
        const int range = 1 << bits;
        for (std::size_t i = 0; i < count; ++i)
            values[i] = static_cast<std::int8_t>((i * 7) % range - range / 2);
        const auto packed = adc013::encode(values, bits);
        const auto expected = adc013::matvec_reference(packed, rows, cols, scales, 64, input, bits);
        for (auto [name, calculate] : {std::pair<const char*, LayerFn>{"reference", &adc013::matvec_reference},
                                       std::pair<const char*, LayerFn>{"streaming", &adc013::matvec_streaming}}) {
            double best_ms = 1e9;
            for (int run = 0; run < 7; ++run) {
                const auto start = std::chrono::steady_clock::now();
                const auto result = calculate(packed, rows, cols, scales, 64, input, bits);
                const auto stop = std::chrono::steady_clock::now();
                if (result != expected) throw std::runtime_error("layer result mismatch");
                if (run) best_ms = std::min(best_ms,
                    std::chrono::duration<double, std::milli>(stop - start).count());
            }
            std::cout << bits << "-bit " << name << " best_ms=" << best_ms
                      << " packed_bytes=" << packed.size()
                      << " dense_intermediate_bytes="
                      << (name == std::string_view("reference") ? count * sizeof(float) : 0)
                      << "\n";
        }
    }
}

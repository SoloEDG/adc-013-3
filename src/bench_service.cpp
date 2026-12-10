#include "consumer.hpp"
#include "kernel.hpp"
#include "service.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <vector>

int main() {
    constexpr std::size_t rows = 256, cols = 512, requests = 8;
    std::vector<std::int8_t> values(rows * cols);
    for (std::size_t i = 0; i < values.size(); ++i)
        values[i] = static_cast<std::int8_t>(static_cast<int>(i % 16) - 8);
    const auto packed = adc013::encode(values, 4);
    std::vector<float> scales((values.size() + 63) / 64, 0.125f);
    std::vector<float> input(cols, 0.25f);
    const auto expected = adc013::matvec_reference(packed, rows, cols, scales, 64, input, 4);
    adc013::LayerService service(packed, rows, cols, scales, 64, 4);
    double best_ms = 1e100;
    for (int run = 0; run < 7; ++run) {
        auto start = std::chrono::steady_clock::now();
        std::vector<std::future<std::vector<float>>> futures;
        for (std::size_t i = 0; i < requests; ++i)
            futures.push_back(service.submit(input));
        for (auto& future : futures) {
            const auto output = future.get();
            if (output.size() != expected.size()) return 1;
            for (std::size_t i = 0; i < output.size(); ++i)
                if (std::abs(output[i] - expected[i]) > 1e-5f) return 1;
        }
        const auto elapsed = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - start).count();
        if (run > 0) best_ms = std::min(best_ms, elapsed);
    }
    std::cout << "requests=" << requests << " weights=" << values.size()
              << " best_ms=" << best_ms << "\n";
}

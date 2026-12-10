#pragma once
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace adc013 {
std::vector<float> matvec_reference(std::span<const std::uint8_t> packed,
                                    std::size_t rows, std::size_t cols,
                                    std::span<const float> scales, std::size_t group_size,
                                    std::span<const float> input, unsigned bits);
std::vector<float> matvec_streaming(std::span<const std::uint8_t> packed,
                                    std::size_t rows, std::size_t cols,
                                    std::span<const float> scales, std::size_t group_size,
                                    std::span<const float> input, unsigned bits);
std::vector<std::vector<float>> batch_inference(
    std::span<const std::uint8_t> packed, std::size_t rows, std::size_t cols,
    std::span<const float> scales, std::size_t group_size,
    std::span<const std::vector<float>> inputs, unsigned bits);
}

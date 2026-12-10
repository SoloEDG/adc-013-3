#include "consumer.hpp"
#include "kernel.hpp"
#include <limits>
#include <stdexcept>

namespace adc013 {
namespace {
std::size_t validate_shape(std::size_t rows, std::size_t cols,
                           std::span<const float> input) {
    if (cols != input.size() || (cols && rows > std::numeric_limits<std::size_t>::max() / cols))
        throw std::invalid_argument("invalid layer shape");
    return rows * cols;
}

std::vector<float> consume(std::span<const float> weights, std::size_t rows,
                           std::size_t cols, std::span<const float> input) {
    std::vector<float> output(rows);
    for (std::size_t row = 0; row < rows; ++row) {
        double sum = 0;
        for (std::size_t col = 0; col < cols; ++col)
            sum += static_cast<double>(weights[row * cols + col]) * input[col];
        output[row] = static_cast<float>(sum);
    }
    return output;
}
}

std::vector<float> matvec_reference(std::span<const std::uint8_t> packed,
                                    std::size_t rows, std::size_t cols,
                                    std::span<const float> scales, std::size_t group_size,
                                    std::span<const float> input, unsigned bits) {
    const std::size_t count = validate_shape(rows, cols, input);
    const auto weights = scalar(packed, count, scales, group_size, bits);
    return consume(weights, rows, cols, input);
}

std::vector<float> matvec_streaming(std::span<const std::uint8_t> packed,
                                    std::size_t rows, std::size_t cols,
                                    std::span<const float> scales, std::size_t group_size,
                                    std::span<const float> input, unsigned bits) {
    const std::size_t count = validate_shape(rows, cols, input);
    validate(packed, count, scales, group_size, bits);
    const unsigned mask = (1u << bits) - 1;
    std::vector<float> output(rows);
    for (std::size_t row = 0; row < rows; ++row) {
        double sum = 0;
        for (std::size_t col = 0; col < cols; ++col) {
            const std::size_t index = row * cols + col;
            const std::size_t bit = index * bits;
            unsigned raw = packed[bit / 8] >> (bit % 8);
            if (bit % 8 + bits > 8) raw |= static_cast<unsigned>(packed[bit / 8 + 1]) << (8 - bit % 8);
            raw &= mask;
            const int value = (raw & (1u << (bits - 1)))
                ? static_cast<int>(raw) - (1 << bits) : static_cast<int>(raw);
            const float weight = scaled(value, scales[index / group_size]);
            sum += static_cast<double>(weight) * input[col];
        }
        output[row] = static_cast<float>(sum);
    }
    return output;
}

std::vector<std::vector<float>> batch_inference(
    std::span<const std::uint8_t> packed, std::size_t rows, std::size_t cols,
    std::span<const float> scales, std::size_t group_size,
    std::span<const std::vector<float>> inputs, unsigned bits) {
    std::vector<std::vector<float>> outputs;
    outputs.reserve(inputs.size());
    for (const auto& input : inputs)
        outputs.push_back(matvec_streaming(packed, rows, cols, scales,
                                           group_size, input, bits));
    return outputs;
}
}

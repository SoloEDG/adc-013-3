#include "service.hpp"
#include "consumer.hpp"
#include "kernel.hpp"
#include <stdexcept>
#include <utility>

namespace adc013 {
struct LayerService::LayerData {
    std::vector<std::uint8_t> packed;
    std::size_t rows;
    std::size_t cols;
    std::vector<float> scales;
    std::size_t group_size;
    unsigned bits;
};

LayerService::LayerService(std::vector<std::uint8_t> packed, std::size_t rows,
                           std::size_t cols, std::vector<float> scales,
                           std::size_t group_size, unsigned bits)
    : data_(std::make_shared<LayerData>(LayerData{
          std::move(packed), rows, cols, std::move(scales), group_size, bits})) {
    if (rows && cols > static_cast<std::size_t>(-1) / rows)
        throw std::invalid_argument("invalid layer shape");
    validate(data_->packed, rows * cols, data_->scales, group_size, bits);
}

std::future<std::vector<float>> LayerService::submit(std::vector<float> input) const {
    auto data = data_;
    return std::async(std::launch::async, [data, input = std::move(input)] {
        return matvec_streaming(data->packed, data->rows, data->cols,
                                data->scales, data->group_size, input, data->bits);
    });
}
}

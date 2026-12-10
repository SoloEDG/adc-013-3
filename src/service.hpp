#pragma once
#include <cstddef>
#include <cstdint>
#include <future>
#include <memory>
#include <span>
#include <vector>

namespace adc013 {
class LayerService {
public:
    LayerService(std::vector<std::uint8_t> packed, std::size_t rows,
                 std::size_t cols, std::vector<float> scales,
                 std::size_t group_size, unsigned bits);
    std::future<std::vector<float>> submit(std::vector<float> input) const;
private:
    struct LayerData;
    std::shared_ptr<const LayerData> data_;
};
}

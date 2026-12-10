#include "stream_layer.hpp"
#include "kernel.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

namespace adc013 {

namespace {
constexpr std::uint64_t kFnvOffset64 = 1469598103934665603ULL;
constexpr std::uint64_t kFnvPrime64 = 1099511628211ULL;
} // namespace

std::uint64_t SegmentedLayer::fingerprint(std::span<const std::uint8_t> data) {
    std::uint64_t hash = kFnvOffset64;
    for (std::uint8_t byte : data) {
        hash ^= static_cast<std::uint64_t>(byte);
        hash *= kFnvPrime64;
    }
    return hash;
}

SegmentedLayer::SegmentedLayer(StreamConfig config, std::span<const float> input)
    : config_(config),
      rows_(config.rows),
      cols_(config.cols),
      count_(0),
      bits_(config.bits),
      group_size_(config.group_size),
      scale_groups_(0),
      expected_bytes_(0),
      input_(input) {
    validate_config();
    count_ = rows_ * cols_; // overflow already ruled out by validate_config
    scale_groups_ = count_ / group_size_ + (count_ % group_size_ != 0 ? 1 : 0);
    expected_bytes_ = (count_ * static_cast<std::size_t>(bits_) + 7u) / 8u;

    if (input_.size() != cols_)
        throw std::invalid_argument("segmented layer input width does not match cols");

    scales_.assign(scale_groups_, 0.0f);
    scale_present_.assign(scale_groups_, 0);
    row_sum_.assign(rows_, 0.0);

    metrics_.total_weights = count_;
    metrics_.expected_packed_bytes = expected_bytes_;
    metrics_.scale_groups = scale_groups_;
    sample_peak();
}

void SegmentedLayer::validate_config() {
    if (bits_ < 2 || bits_ > 8)
        throw std::invalid_argument("unsupported bit width (expected 2..8)");
    if (group_size_ == 0)
        throw std::invalid_argument("group_size must be positive");
    if (rows_ == 0 || cols_ == 0)
        throw std::invalid_argument("layer shape must be nonempty");
    if (rows_ > std::numeric_limits<std::size_t>::max() / cols_)
        throw std::invalid_argument("layer shape multiplication overflow");
    const std::size_t count = rows_ * cols_;
    if (count > std::numeric_limits<std::size_t>::max() / static_cast<std::size_t>(bits_))
        throw std::invalid_argument("weight count too large for bit packing");
}

void SegmentedLayer::ensure_active() const {
    if (state_ == StreamState::Failed)
        throw StreamError("segmented layer session is failed; no result can be published");
    if (state_ == StreamState::Complete)
        throw StreamError("segmented layer session already finished");
}

void SegmentedLayer::sample_peak() {
    metrics_.buffer_bytes = window_.size();
    metrics_.peak_buffer_bytes = std::max(metrics_.peak_buffer_bytes, window_.size());
    const std::size_t pending =
        window_.size() +
        row_sum_.size() * sizeof(double) +
        scales_.size() * sizeof(float) +
        scale_present_.size() * sizeof(std::uint8_t) +
        ready_.size() * sizeof(std::pair<std::size_t, float>) +
        block_ledger_.size() * sizeof(BlockRecord);
    // unordered_map node/allocator overhead is intentionally outside the
    // counted engine state; the ledger records themselves are exact.
    metrics_.peak_pending_bytes = std::max(metrics_.peak_pending_bytes, pending);
}

void SegmentedLayer::compact_window() {
    // Bytes strictly before the first byte of the next undecoded weight can
    // never be read again.  Advancing base_ and erasing that prefix keeps the
    // retained window proportional to the unconsumed frontier rather than to
    // the whole code stream.
    const std::size_t cut = (next_weight_ * static_cast<std::size_t>(bits_)) / 8u;
    if (cut > base_) {
        const std::size_t drop = cut - base_;
        window_.erase(window_.begin(),
                       window_.begin() + static_cast<std::ptrdiff_t>(drop));
        base_ = cut;
    }
}

void SegmentedLayer::append(std::span<const std::uint8_t> chunk) {
    ensure_active();
    if (chunk.empty())
        return;
    if (chunk.size() > expected_bytes_ - write_end_) {
        state_ = StreamState::Failed;
        ready_.clear();
        throw StreamError("appended segment extends beyond the expected packed stream");
    }
    window_.insert(window_.end(), chunk.begin(), chunk.end());
    write_end_ += chunk.size();
    ++metrics_.appended_chunks;
    metrics_.received_packed_bytes = write_end_;
    sample_peak(); // capture the growth before pumping and compaction
    pump();
}

void SegmentedLayer::receive_block(std::uint64_t block_id, std::size_t offset,
                                  std::span<const std::uint8_t> data) {
    ensure_active();
    if (data.empty())
        throw std::invalid_argument("identified block must be nonempty");
    if (offset > expected_bytes_ || data.size() > expected_bytes_ - offset) {
        state_ = StreamState::Failed;
        ready_.clear();
        throw StreamError("block lies outside the expected packed stream");
    }

    const std::uint64_t digest = fingerprint(data);
    const auto known = block_ledger_.find(block_id);
    if (known != block_ledger_.end()) {
        const BlockRecord& record = known->second;
        if (record.offset != offset || record.length != data.size() ||
            record.digest != digest) {
            state_ = StreamState::Failed;
            ready_.clear();
            ++metrics_.conflict_events;
            throw StreamConflict(
                "block id reused with a different offset, length or content");
        }
        // Identical re-delivery: safe to retain every accumulated result.
        ++metrics_.duplicate_blocks;
        return;
    }

    // New blocks tile the stream in order.  A block landing before/after the
    // frontier under a fresh id would be an unordered/overlapping protocol;
    // retransmissions must reuse the original block id and hit the ledger.
    if (offset != write_end_) {
        state_ = StreamState::Failed;
        ready_.clear();
        throw StreamError("new block does not continue the contiguous stream frontier");
    }

    block_ledger_.emplace(block_id, BlockRecord{offset, data.size(), digest});
    metrics_.block_records = block_ledger_.size();

    window_.insert(window_.end(), data.begin(), data.end());
    write_end_ = offset + data.size();
    metrics_.received_packed_bytes = write_end_;
    sample_peak();
    pump();
}

void SegmentedLayer::set_scales(std::span<const float> scales) {
    ensure_active();
    if (scales.size() < scale_groups_)
        throw std::invalid_argument("scale span has fewer groups than the layer needs");
    for (std::size_t group = 0; group < scale_groups_; ++group) {
        const float scale = scales[group];
        if (!std::isfinite(scale))
            throw std::invalid_argument("nonfinite scale parameter");
        scales_[group] = scale;
        scale_present_[group] = 1;
    }
    metrics_.scales_received = scale_groups_;
    sample_peak();
    pump();
}

void SegmentedLayer::receive_scale(std::size_t group, float scale) {
    ensure_active();
    if (group >= scale_groups_)
        throw std::out_of_range("scale group index out of range");
    if (!std::isfinite(scale))
        throw std::invalid_argument("nonfinite scale parameter");
    if (scale_present_[group] && scales_[group] != scale) {
        state_ = StreamState::Failed;
        ready_.clear();
        ++metrics_.conflict_events;
        throw StreamConflict("scale group re-delivered with a different value");
    }
    if (!scale_present_[group]) {
        scale_present_[group] = 1;
        scales_[group] = scale;
        ++metrics_.scales_received;
    }
    sample_peak();
    pump();
}

void SegmentedLayer::receive_scales(std::size_t group_offset,
                                    std::span<const float> scales) {
    ensure_active();
    if (group_offset > scale_groups_ || scales.size() > scale_groups_ - group_offset)
        throw std::out_of_range("scale span exceeds the layer group count");
    for (std::size_t k = 0; k < scales.size(); ++k) {
        const std::size_t group = group_offset + k;
        const float scale = scales[k];
        if (!std::isfinite(scale))
            throw std::invalid_argument("nonfinite scale parameter");
        if (scale_present_[group] && scales_[group] != scale) {
            state_ = StreamState::Failed;
            ready_.clear();
            ++metrics_.conflict_events;
            throw StreamConflict("scale group re-delivered with a different value");
        }
        if (!scale_present_[group]) {
            scale_present_[group] = 1;
            scales_[group] = scale;
            ++metrics_.scales_received;
        }
    }
    sample_peak();
    pump();
}

std::size_t SegmentedLayer::pump() {
    if (state_ != StreamState::Receiving)
        return 0;

    std::size_t newly_completed_rows = 0;
    try {
        while (next_weight_ < count_) {
            const std::size_t index = next_weight_;
            const std::size_t group = index / group_size_;
            if (!scale_present_[group])
                break; // late scale: keep the bytes and the cursor where they are

            const std::size_t bit = index * static_cast<std::size_t>(bits_);
            const std::size_t first_byte = bit / 8u;
            const unsigned shift = static_cast<unsigned>(bit % 8u);
            const std::size_t last_byte = (bit + static_cast<std::size_t>(bits_) - 1u) / 8u;
            const std::size_t window_end = base_ + window_.size();
            if (last_byte >= window_end)
                break; // the field crosses a segment boundary and its last byte is missing

            // Same extraction as scalar()/matvec_streaming(); the two-byte read
            // is what makes 3/5-bit fields crossing byte and 64-bit word
            // boundaries decode identically.
            unsigned raw = static_cast<unsigned>(window_[first_byte - base_]) >> shift;
            if (shift + bits_ > 8u) {
                raw |= static_cast<unsigned>(window_[first_byte + 1u - base_])
                       << (8u - shift);
            }
            raw &= (1u << bits_) - 1u;
            const int value = (raw & (1u << (bits_ - 1u)))
                ? static_cast<int>(raw) - (1 << bits_)
                : static_cast<int>(raw);

            // Exact same float product and double accumulation order as the
            // one-shot reference, so row outputs compare bit-for-bit.
            const float weight = adc013::scaled(value, scales_[group]);
            const std::size_t row = index / cols_;
            row_sum_[row] += static_cast<double>(weight) *
                             static_cast<double>(input_[index % cols_]);

            ++next_weight_;
            if (next_weight_ % cols_ == 0) {
                const std::size_t completed_row = next_weight_ / cols_ - 1;
                const float row_output = static_cast<float>(row_sum_[completed_row]);
                ready_.emplace_back(completed_row, row_output);
                ++completed_rows_;
                ++newly_completed_rows;
            }
        }
    } catch (...) {
        state_ = StreamState::Failed;
        ready_.clear();
        metrics_.accumulated_weights = next_weight_;
        throw;
    }

    metrics_.accumulated_weights = next_weight_;
    metrics_.completed_rows = completed_rows_;
    compact_window();
    sample_peak();
    return newly_completed_rows;
}

std::vector<std::pair<std::size_t, float>> SegmentedLayer::take_ready_rows() {
    std::vector<std::pair<std::size_t, float>> drained;
    drained.swap(ready_);
    return drained;
}

std::vector<float> SegmentedLayer::finish() {
    if (state_ == StreamState::Failed)
        throw StreamError("segmented layer session failed; no result published");
    if (next_weight_ != count_ || write_end_ != expected_bytes_ ||
        metrics_.scales_received != scale_groups_) {
        throw StreamTruncated(
            "incomplete segmented layer: packed bytes " +
            std::to_string(write_end_) + "/" + std::to_string(expected_bytes_) +
            ", weights " + std::to_string(next_weight_) + "/" + std::to_string(count_) +
            ", scales " + std::to_string(metrics_.scales_received) + "/" +
            std::to_string(scale_groups_));
    }
    std::vector<float> output(rows_);
    for (std::size_t row = 0; row < rows_; ++row)
        output[row] = static_cast<float>(row_sum_[row]);
    state_ = StreamState::Complete;
    return output;
}

std::vector<float> matvec_segmented_append(
    std::span<const std::uint8_t> packed, std::size_t rows, std::size_t cols,
    std::span<const float> scales, std::size_t group_size,
    std::span<const float> input, unsigned bits, std::size_t chunk_bytes,
    StreamMetrics* metrics_out) {
    if (chunk_bytes == 0)
        throw std::invalid_argument("chunk_bytes must be positive");
    SegmentedLayer layer(StreamConfig{rows, cols, bits, group_size}, input);
    layer.set_scales(scales);
    std::size_t previous = 0;
    while (previous < packed.size()) {
        const std::size_t end = std::min(previous + chunk_bytes, packed.size());
        layer.append(packed.subspan(previous, end - previous));
        (void)layer.take_ready_rows();
        previous = end;
    }
    std::vector<float> output = layer.finish();
    if (metrics_out != nullptr)
        *metrics_out = layer.metrics();
    return output;
}

} // namespace adc013

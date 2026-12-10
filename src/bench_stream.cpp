// Segmented-layer benchmark:
//   * time until the FIRST row output becomes available while the packed
//     stream is fed in arbitrary byte chunks (the streaming feature);
//   * the one-shot reference, which can only start after the ENTIRE packed
//     code stream is staged and then computes the whole layer;
//   * peak engine-owned pending state versus the reference's full code-stream
//     staging plus the dense decoded-weight intermediate.
//
// This is an in-process segmentation benchmark: chunk delivery is modeled by
// calls into the receiver (no network or sleep latency).  The latency claim
// is therefore about processing-to-first-output and the byte-progress
// threshold at which the first row is provably complete.
#include "consumer.hpp"
#include "kernel.hpp"
#include "stream_layer.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <iostream>
#include <numeric>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point start, Clock::time_point stop) {
    return std::chrono::duration<double, std::milli>(stop - start).count();
}

bool bits_equal(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() &&
           std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

bool same_float_bits(float a, float b) {
    return std::memcmp(&a, &b, sizeof(float)) == 0;
}

std::vector<std::size_t> chunk_ends(std::size_t size, std::size_t chunk) {
    std::vector<std::size_t> ends;
    for (std::size_t end = chunk; end < size; end += chunk)
        ends.push_back(end);
    ends.push_back(size);
    return ends;
}

// Feed until row 0 is finalized; returns its bit-exact value and reports the
// number of packed bytes received at the moment it became available.  Chunks
// are iterated inline so the chunk=1 measurement does not build an end table
// for the whole stream.
float first_row_latency_run(const adc013::StreamConfig& cfg,
                            std::span<const float> input,
                            std::span<const std::uint8_t> blob,
                            std::span<const float> scales,
                            std::size_t chunk, std::size_t* bytes_at_first_row) {
    adc013::SegmentedLayer layer(cfg, input);
    layer.set_scales(scales);
    std::size_t prev = 0;
    while (prev < blob.size()) {
        const std::size_t end = std::min(prev + chunk, blob.size());
        layer.append(blob.subspan(prev, end - prev));
        auto ready = layer.take_ready_rows();
        for (const auto& [row, value] : ready) {
            if (row == 0) {
                *bytes_at_first_row = layer.metrics().received_packed_bytes;
                return value;
            }
        }
        prev = end;
    }
    throw std::runtime_error("first row never became ready");
}

std::vector<float> full_stream_run(const adc013::StreamConfig& cfg,
                                   std::span<const float> input,
                                   std::span<const std::uint8_t> blob,
                                   std::span<const float> scales,
                                   std::size_t chunk,
                                   adc013::StreamMetrics* metrics_out) {
    adc013::SegmentedLayer layer(cfg, input);
    layer.set_scales(scales);
    std::size_t prev = 0;
    while (prev < blob.size()) {
        const std::size_t end = std::min(prev + chunk, blob.size());
        layer.append(blob.subspan(prev, end - prev));
        (void)layer.take_ready_rows();
        prev = end;
    }
    auto output = layer.finish();
    if (metrics_out != nullptr)
        *metrics_out = layer.metrics();
    return output;
}

template <class F>
double best_of_seven(F&& run) {
    double best = 1e100;
    for (int run_index = 0; run_index < 7; ++run_index) {
        const auto start = Clock::now();
        run();
        const double ms = elapsed_ms(start, Clock::now());
        if (run_index != 0)
            best = std::min(best, ms); // first iteration warms caches/allocators
    }
    return best;
}

} // namespace

int main() {
    constexpr std::size_t rows = 512;
    constexpr std::size_t cols = 1024;
    constexpr std::size_t count = rows * cols;
    constexpr std::size_t group_size = 64;

    std::vector<float> input(cols);
    for (std::size_t c = 0; c < cols; ++c)
        input[c] = static_cast<float>(c % 9) * 0.125f;
    const std::vector<float> scales(count / group_size, 0.25f);

    double global_checksum = 0.0;

    for (unsigned bits : {3u, 4u, 5u}) {
        std::vector<std::int8_t> values(count);
        const int range = 1 << bits;
        for (std::size_t i = 0; i < count; ++i)
            values[i] = static_cast<std::int8_t>((i * 7) % range - range / 2);
        const auto packed = adc013::encode(values, bits);
        const adc013::StreamConfig cfg{rows, cols, bits, group_size};
        const auto expected = adc013::matvec_reference(
            packed, rows, cols, scales, group_size, input, bits);

        std::cout << "=== " << bits << "-bit layer: rows=" << rows
                  << " cols=" << cols << " weights=" << count
                  << " group_size=" << group_size
                  << " packed_bytes=" << packed.size()
                  << " scale_groups=" << scales.size() << " ===\n";

        // One-shot reference compute on the already-complete blob.
        double ref_best = 1e100;
        double ref_checksum = 0.0;
        for (int run_index = 0; run_index < 7; ++run_index) {
            const auto start = Clock::now();
            const auto out = adc013::matvec_reference(
                packed, rows, cols, scales, group_size, input, bits);
            const double ms = elapsed_ms(start, Clock::now());
            if (!bits_equal(out, expected))
                throw std::runtime_error("reference self-mismatch");
            if (run_index != 0)
                ref_best = std::min(ref_best, ms);
            if (run_index == 0)
                ref_checksum = std::accumulate(out.begin(), out.end(), 0.0);
        }
        std::cout << "reference_one_shot_compute best_ms=" << ref_best
                  << " checksum=" << ref_checksum << "\n";

        // Reference timeline including segmented arrival into the full staging
        // buffer: every chunk is copied before the one-shot layer may start.
        const std::size_t arrival_chunk = 64;
        double ref_wait_best = 1e100;
        for (int run_index = 0; run_index < 7; ++run_index) {
            std::vector<std::uint8_t> staged;
            staged.reserve(packed.size());
            const auto start = Clock::now();
            for (std::size_t end : chunk_ends(packed.size(), arrival_chunk)) {
                const std::size_t prev = staged.size();
                staged.insert(staged.end(), packed.begin() + prev,
                              packed.begin() + end);
            }
            const auto out = adc013::matvec_reference(
                staged, rows, cols, scales, group_size, input, bits);
            const double ms = elapsed_ms(start, Clock::now());
            if (!bits_equal(out, expected))
                throw std::runtime_error("staged reference mismatch");
            if (run_index != 0)
                ref_wait_best = std::min(ref_wait_best, ms);
        }
        std::cout << "reference_wait_for_full_stream best_ms=" << ref_wait_best
                  << " (arrival staging + one-shot compute, chunk="
                  << arrival_chunk << ")\n";

        // Streaming time-to-first-row for several byte split granularities.
        const std::size_t first_row_bytes_threshold =
            (cols * bits + 7) / 8; // bytes covering weights 0..cols-1
        for (std::size_t chunk : {std::size_t{1}, std::size_t{64},
                                  std::size_t{1024}}) {
            std::size_t bytes_at_first = 0;
            float first_value = 0.0f;
            const double first_ms = best_of_seven([&] {
                first_value = first_row_latency_run(
                    cfg, input, packed, scales, chunk, &bytes_at_first);
                global_checksum += static_cast<double>(first_value);
            });
            if (!same_float_bits(first_value, expected[0]))
                throw std::runtime_error("streaming first row mismatch");
            const double fraction =
                static_cast<double>(bytes_at_first) /
                static_cast<double>(packed.size());
            std::cout << "stream_first_row chunk=" << chunk
                      << " best_ms=" << first_ms
                      << " at_bytes=" << bytes_at_first
                      << " (threshold=" << first_row_bytes_threshold << ")"
                      << " byte_fraction=" << fraction
                      << " vs_reference_wait_speedup=" << ref_wait_best / first_ms
                      << " row0_bits_match=yes\n";
        }

        // Full segmented run: total time, exact output and pending-state peak
        // on the id-less append (sliding window) path.
        adc013::StreamMetrics metrics;
        const auto streamed = full_stream_run(
            cfg, input, packed, scales, 64, &metrics);
        if (!bits_equal(streamed, expected))
            throw std::runtime_error("streaming full output mismatch");
        const double full_ms = best_of_seven([&] {
            const auto out = full_stream_run(cfg, input, packed, scales, 64, nullptr);
            global_checksum += std::accumulate(out.begin(), out.end(), 0.0);
            if (!bits_equal(out, expected))
                throw std::runtime_error("timed streaming run mismatch");
        });

        const std::size_t reference_staging_bytes =
            packed.size() + count * sizeof(float) + rows * sizeof(float) +
            scales.size() * sizeof(float);
        const std::size_t accumulator_bytes = rows * sizeof(double);
        const std::size_t scale_bytes = scales.size() * sizeof(float);
        std::cout << "stream_full_layer chunk=64 best_ms=" << full_ms
                  << " output_bits_match=yes\n";
        std::cout << "pending_state_peak append_path: peak_pending="
                  << metrics.peak_pending_bytes << "B"
                  << " peak_window=" << metrics.peak_buffer_bytes << "B"
                  << " row_accumulators=" << accumulator_bytes << "B"
                  << " scale_storage=" << scale_bytes << "B"
                  << " accumulated_weights=" << metrics.accumulated_weights
                  << "/" << count << " completed_rows=" << metrics.completed_rows
                  << "\n";
        std::cout << "full_stream_staging reference: packed_code_stream="
                  << packed.size() << "B"
                  << " dense_decoded_weights=" << count * sizeof(float) << "B"
                  << " output+scales="
                  << rows * sizeof(float) + scales.size() * sizeof(float) << "B"
                  << " total=" << reference_staging_bytes << "B"
                  << " pending_vs_staging_ratio="
                  << static_cast<double>(metrics.peak_pending_bytes) /
                         static_cast<double>(reference_staging_bytes)
                  << "\n";

        // Identified-block path with the redelivery ledger at a coarser block
        // size: the ledger is small metadata, not a second code-stream copy.
        {
            constexpr std::size_t block = 4096;
            adc013::SegmentedLayer block_layer(cfg, input);
            block_layer.set_scales(scales);
            std::size_t prev = 0;
            std::uint64_t block_id = 1;
            while (prev < packed.size()) {
                const std::size_t end = std::min(prev + block, packed.size());
                block_layer.receive_block(block_id++, prev,
                                          std::span<const std::uint8_t>(packed.data() + prev,
                                                                       end - prev));
                (void)block_layer.take_ready_rows();
                prev = end;
            }
            const auto block_out = block_layer.finish();
            if (!bits_equal(block_out, expected))
                throw std::runtime_error("block path mismatch");
            const auto& bm = block_layer.metrics();
            std::cout << "pending_state_peak block_path block_bytes=" << block
                      << " blocks=" << bm.block_records
                      << " peak_pending=" << bm.peak_pending_bytes << "B"
                      << " peak_window=" << bm.peak_buffer_bytes << "B"
                      << " duplicate_redeliveries=" << bm.duplicate_blocks
                      << " output_bits_match=yes\n";
        }
        std::cout << "\n";
    }

    std::cout << "checksum_sink=" << global_checksum
              << " (keeps timed work observable); correctness matrix is in "
                 "'make stream-check'\n";
    return 0;
}

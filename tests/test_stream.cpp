// Verification for the segmented (streaming) low-bit layer receiver.
//
// Covers, for 3/5 bit in particular:
//   * arbitrary byte splits (fixed chunks, every two-cut split, random cuts),
//     via both the id-less append path and the identified block path;
//   * values crossing byte and 64-bit word boundaries and sub-group tails;
//   * early per-row outputs being bit-identical to the one-shot reference;
//   * scales arriving late / out of order / interleaved with weight bytes;
//   * idempotent block redelivery and conflicting re-delivery;
//   * truncation without publication and successful resume;
//   * non-finite decode rejection and pending-state accounting bounds.
#include "consumer.hpp"
#include "kernel.hpp"
#include "stream_layer.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int g_runs = 0;
int g_checks = 0;

#define CHECK(cond)                                                            \
    do {                                                                       \
        ++g_checks;                                                            \
        if (!(cond)) {                                                         \
            std::cerr << "CHECK failed: " << #cond << " at " << __FILE__ << ":" \
                      << __LINE__ << "\n";                                     \
            std::abort();                                                      \
        }                                                                      \
    } while (0)

bool same_float_bits(float a, float b) {
    return std::memcmp(&a, &b, sizeof(float)) == 0;
}

bool same_vector_bits(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() &&
           std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

// A byte segment of an owning packed vector (vectors themselves have no
// subspan; spans do).
std::span<const std::uint8_t> seg(const std::vector<std::uint8_t>& blob,
                                  std::size_t offset, std::size_t length) {
    return std::span<const std::uint8_t>(blob.data() + offset, length);
}

std::vector<float> make_scales(std::size_t groups, float base) {
    std::vector<float> scales(groups);
    for (std::size_t g = 0; g < groups; ++g)
        scales[g] = base * static_cast<float>((g % 7) + 1); // exact binary fractions
    return scales;
}

std::vector<float> make_input(std::size_t cols) {
    std::vector<float> input(cols);
    for (std::size_t c = 0; c < cols; ++c)
        input[c] = static_cast<float>(c % 9) * 0.125f;
    return input;
}

std::vector<std::int8_t> make_values(std::size_t count, unsigned bits,
                                     std::uint64_t seed_salt = 0) {
    const int range = 1 << bits;
    std::vector<std::int8_t> values(count);
    for (std::size_t i = 0; i < count; ++i) {
        const std::size_t k = (i * 7u + static_cast<std::size_t>(seed_salt)) %
                              static_cast<std::size_t>(range);
        values[i] = static_cast<std::int8_t>(static_cast<int>(k) - range / 2);
    }
    return values;
}

struct FeedResult {
    std::vector<float> output;
    std::vector<std::pair<std::size_t, float>> rows;
    adc013::StreamMetrics metrics;
};

// Feed blob through SegmentedLayer using the given absolute segment end
// offsets (the final end must equal blob.size()).
FeedResult feed_append_cuts(const adc013::StreamConfig& cfg,
                            std::span<const float> input,
                            std::span<const std::uint8_t> blob,
                            std::span<const float> scales,
                            const std::vector<std::size_t>& ends,
                            bool scales_first = true) {
    adc013::SegmentedLayer layer(cfg, input);
    if (scales_first)
        layer.set_scales(scales);
    FeedResult result;
    std::size_t prev = 0;
    for (std::size_t end : ends) {
        CHECK(end > prev && end <= blob.size());
        layer.append(blob.subspan(prev, end - prev));
        auto ready = layer.take_ready_rows();
        result.rows.insert(result.rows.end(), ready.begin(), ready.end());
        prev = end;
    }
    result.output = layer.finish();
    result.metrics = layer.metrics();
    return result;
}

std::vector<std::size_t> fixed_ends(std::size_t size, std::size_t chunk) {
    std::vector<std::size_t> ends;
    for (std::size_t end = chunk; end < size; end += chunk)
        ends.push_back(end);
    ends.push_back(size);
    return ends;
}

std::vector<std::size_t> random_cuts(std::size_t size, std::mt19937_64& rng) {
    std::vector<std::size_t> cuts;
    if (size >= 2) {
        std::uniform_int_distribution<std::size_t> dist(1, size - 1);
        const std::size_t segments = 2 + rng() % 10;
        for (std::size_t k = 0; k < segments - 1; ++k)
            cuts.push_back(dist(rng));
        std::sort(cuts.begin(), cuts.end());
        cuts.erase(std::unique(cuts.begin(), cuts.end()), cuts.end());
    }
    cuts.push_back(size);
    return cuts;
}

void check_row_log_order(const FeedResult& result, std::size_t rows,
                         const std::vector<float>& expected) {
    CHECK(result.rows.size() == rows);
    for (std::size_t r = 0; r < rows; ++r) {
        CHECK(result.rows[r].first == r);
        CHECK(same_float_bits(result.rows[r].second, expected[r]));
    }
}

// Full correctness matrix for one (bits, shape, group) scenario.
void matrix_scenario(unsigned bits, std::size_t rows, std::size_t cols,
                    std::size_t group, std::mt19937_64& rng) {
    const std::size_t count = rows * cols;
    const auto values = make_values(count, bits);
    const auto blob = adc013::encode(values, bits);
    const std::size_t groups = count / group + (count % group != 0);
    const auto scales = make_scales(groups, 0.25f);
    const auto input = make_input(cols);
    const adc013::StreamConfig cfg{rows, cols, bits, group};
    const auto expected =
        adc013::matvec_reference(blob, rows, cols, scales, group, input, bits);

    ++g_runs;
    // One-shot whole blob through the segmented engine.
    {
        auto result = feed_append_cuts(cfg, input, blob, scales, {blob.size()});
        CHECK(same_vector_bits(result.output, expected));
        check_row_log_order(result, rows, expected);
    }
    // Fixed byte chunk sizes, including 1-byte slices and sizes that do not
    // align with bit, byte or 64-bit-word boundaries.
    for (std::size_t chunk : {1u, 2u, 3u, 7u, 8u, 13u, 64u, 257u}) {
        if (chunk >= blob.size())
            continue;
        auto result = feed_append_cuts(cfg, input, blob, scales,
                                       fixed_ends(blob.size(), chunk));
        CHECK(same_vector_bits(result.output, expected));
        check_row_log_order(result, rows, expected);
        ++g_runs;
    }
    // Every possible single byte cut (two segments).
    for (std::size_t cut = 1; cut < blob.size(); ++cut) {
        auto result = feed_append_cuts(cfg, input, blob, scales, {cut, blob.size()});
        CHECK(same_vector_bits(result.output, expected));
        CHECK(result.rows.size() == rows);
        for (std::size_t r = 0; r < rows; ++r)
            CHECK(same_float_bits(result.rows[r].second, expected[r]));
        ++g_runs;
    }
    // Deterministic arbitrary multi-cut partitions.
    for (int trial = 0; trial < 48; ++trial) {
        auto ends = random_cuts(blob.size(), rng);
        auto result = feed_append_cuts(cfg, input, blob, scales, ends);
        CHECK(same_vector_bits(result.output, expected));
        check_row_log_order(result, rows, expected);
        ++g_runs;
    }
    // Same partitions through the identified-block path with per-block ids.
    {
        auto ends = random_cuts(blob.size(), rng);
        adc013::SegmentedLayer layer(cfg, input);
        layer.set_scales(scales);
        std::vector<std::pair<std::size_t, float>> row_log;
        std::size_t prev = 0;
        std::uint64_t id = 1;
        for (std::size_t end : ends) {
            layer.receive_block(id++, prev, seg(blob, prev, end - prev));
            auto ready = layer.take_ready_rows();
            row_log.insert(row_log.end(), ready.begin(), ready.end());
            prev = end;
        }
        const auto output = layer.finish();
        CHECK(same_vector_bits(output, expected));
        CHECK(row_log.size() == rows);
        for (std::size_t r = 0; r < rows; ++r) {
            CHECK(row_log[r].first == r);
            CHECK(same_float_bits(row_log[r].second, expected[r]));
        }
        ++g_runs;
    }
}

// Hand-built cross-word cases: a distinctive value sitting exactly on the
// 64-bit word boundary for 3-bit (index 21) and 5-bit (index 12) packing.
void cross_word_hand_cases() {
    // 3-bit, weight 21 starts at bit 63 and spills into the next 64-bit word.
    {
        constexpr std::size_t cols = 24;
        std::vector<std::int8_t> values(cols, 0);
        values[21] = -4; // raw 100: bits 63..65 straddle bytes 7 and 8
        const auto blob = adc013::encode(values, 3);
        CHECK((21 * 3) % 64 == 63);
        CHECK(blob.size() == (cols * 3 + 7) / 8);
        const std::vector<float> scales(cols, 1.0f);
        const std::vector<float> input(cols, 1.0f);
        const adc013::StreamConfig cfg{1, cols, 3, 1};
        const auto expected =
            adc013::matvec_reference(blob, 1, cols, scales, 1, input, 3);
        CHECK(same_float_bits(expected[0], -4.0f));
        for (std::size_t cut : {std::size_t{1}, std::size_t{7}, std::size_t{8},
                                std::size_t{9}}) {
            if (cut >= blob.size())
                continue;
            auto result = feed_append_cuts(cfg, input, blob, scales,
                                           {cut, blob.size()});
            CHECK(same_vector_bits(result.output, expected));
            CHECK(same_float_bits(result.output[0], -4.0f));
        }
        auto bytewise = feed_append_cuts(cfg, input, blob, scales,
                                         fixed_ends(blob.size(), 1));
        CHECK(same_vector_bits(bytewise.output, expected));
    }
    // 5-bit, weight 12 starts at bit 60 and crosses the word boundary.
    {
        constexpr std::size_t cols = 14;
        std::vector<std::int8_t> values(cols, 0);
        values[12] = -16; // minimum 5-bit signed code 10000
        const auto blob = adc013::encode(values, 5);
        CHECK((12 * 5) % 64 == 60);
        const std::vector<float> scales(cols, 1.0f);
        const std::vector<float> input(cols, 1.0f);
        const adc013::StreamConfig cfg{1, cols, 5, 1};
        const auto expected =
            adc013::matvec_reference(blob, 1, cols, scales, 1, input, 5);
        CHECK(same_float_bits(expected[0], -16.0f));
        for (std::size_t cut : {std::size_t{7}, std::size_t{8}}) {
            auto result = feed_append_cuts(cfg, input, blob, scales,
                                           {cut, blob.size()});
            CHECK(same_vector_bits(result.output, expected));
            CHECK(same_float_bits(result.output[0], -16.0f));
        }
    }
    // 4-bit nibbles never cross bytes but still exercise the split matrix.
    {
        constexpr std::size_t cols = 17;
        std::vector<std::int8_t> values(cols);
        for (std::size_t i = 0; i < cols; ++i)
            values[i] = static_cast<std::int8_t>((i * 5) % 16 - 8);
        const auto blob = adc013::encode(values, 4);
        const std::vector<float> scales(cols / 4 + 1, 0.5f);
        const std::vector<float> input(cols, 1.0f);
        const adc013::StreamConfig cfg{1, cols, 4, 4};
        const auto expected =
            adc013::matvec_reference(blob, 1, cols, scales, 4, input, 4);
        auto result = feed_append_cuts(cfg, input, blob, scales,
                                       fixed_ends(blob.size(), 1));
        CHECK(same_vector_bits(result.output, expected));
    }
}

// Groups whose final group is shorter than group_size, plus the partial
// final packed byte.
void tail_group_cases() {
    // count=10, group=3 -> groups of 3,3,3,1; last scale gates weight 9 only.
    {
        constexpr std::size_t rows = 1, cols = 10, group = 3;
        std::vector<std::int8_t> values(cols, 0);
        values[9] = 1; // sole member of the tail group
        const auto blob = adc013::encode(values, 3);
        CHECK(blob.size() == 4); // 30 bits -> 4 bytes, last byte partial
        const std::vector<float> scales{1.0f, 2.0f, 3.0f, 4.0f};
        const std::vector<float> input(cols, 1.0f);
        const adc013::StreamConfig cfg{rows, cols, 3, group};
        const auto expected =
            adc013::matvec_reference(blob, rows, cols, scales, group, input, 3);
        CHECK(same_float_bits(expected[0], 4.0f));
        for (auto ends : {std::vector<std::size_t>{1, 2, 3, 4},
                          std::vector<std::size_t>{2, 4},
                          std::vector<std::size_t>{4}}) {
            auto result = feed_append_cuts(cfg, input, blob, scales, ends);
            CHECK(same_vector_bits(result.output, expected));
            CHECK(result.metrics.scale_groups == 4);
        }
    }
    // count=11, group=3 -> tail group has two weights.
    {
        constexpr std::size_t cols = 11, group = 3;
        std::vector<std::int8_t> values(cols, 0);
        values[9] = 1;
        values[10] = 1;
        const auto blob = adc013::encode(values, 5);
        const std::vector<float> scales{1.0f, 2.0f, 3.0f, 4.0f};
        const std::vector<float> input(cols, 1.0f);
        const adc013::StreamConfig cfg{1, cols, 5, group};
        const auto expected =
            adc013::matvec_reference(blob, 1, cols, scales, group, input, 5);
        CHECK(same_float_bits(expected[0], 8.0f)); // (1+1) * 4
        auto result = feed_append_cuts(cfg, input, blob, scales,
                                       fixed_ends(blob.size(), 1));
        CHECK(same_vector_bits(result.output, expected));
    }
    // Multi-row layer where the last row ends inside a short tail group.
    {
        constexpr std::size_t rows = 3, cols = 5, group = 7; // count 15 -> 3 groups, tail 1
        const auto values = make_values(rows * cols, 5);
        const auto blob = adc013::encode(values, 5);
        const auto scales = make_scales(3, 0.125f);
        const auto input = make_input(cols);
        const adc013::StreamConfig cfg{rows, cols, 5, group};
        const auto expected =
            adc013::matvec_reference(blob, rows, cols, scales, group, input, 5);
        std::mt19937_64 tail_rng(0xABCDEF);
        auto result = feed_append_cuts(cfg, input, blob, scales,
                                      random_cuts(blob.size(), tail_rng));
        CHECK(same_vector_bits(result.output, expected));
        check_row_log_order(result, rows, expected);
    }
}

// With 1-byte segments and all scales present, row r becomes available at the
// exact byte boundary covering its last weight.
void first_output_boundary() {
    constexpr std::size_t rows = 7, cols = 13, group = 7;
    constexpr unsigned bits = 3;
    const auto values = make_values(rows * cols, bits);
    const auto blob = adc013::encode(values, bits);
    const auto scales = make_scales(rows * cols / group + 1, 0.125f);
    const auto input = make_input(cols);
    const adc013::StreamConfig cfg{rows, cols, bits, group};
    const auto expected =
        adc013::matvec_reference(blob, rows, cols, scales, group, input, bits);

    adc013::SegmentedLayer layer(cfg, input);
    layer.set_scales(scales);
    std::vector<std::size_t> emit_bytes(rows, 0);
    std::size_t emitted = 0;
    for (std::size_t byte = 0; byte < blob.size(); ++byte) {
        layer.append(seg(blob, byte, 1));
        auto ready = layer.take_ready_rows();
        for (auto [row, value] : ready) {
            CHECK(emit_bytes[row] == 0);
            emit_bytes[row] = layer.metrics().received_packed_bytes;
            CHECK(same_float_bits(value, expected[row]));
            CHECK(row == emitted);
            ++emitted;
        }
    }
    CHECK(emitted == rows);
    for (std::size_t r = 0; r < rows; ++r) {
        const std::size_t last_index = (r + 1) * cols - 1;
        const std::size_t needed_bytes = (last_index * bits + bits + 7) / 8;
        CHECK(emit_bytes[r] == needed_bytes);
    }
    CHECK(same_vector_bits(layer.finish(), expected));
    // Row 0 is ready after ceil(cols*bits/8) bytes, far before the whole
    // layer's packed stream (rows*cols*bits/8 bytes).
    CHECK(emit_bytes[0] < blob.size());
    std::cout << "first row output after " << emit_bytes[0] << "/" << blob.size()
              << " packed bytes (" << 100.0 * emit_bytes[0] / blob.size()
              << "% of the stream)\n";
}

// Scales arrive only after every weight byte, and then in reverse group order.
void late_scales() {
    constexpr std::size_t rows = 4, cols = 16, group = 8; // 8 groups
    constexpr unsigned bits = 3;
    const auto values = make_values(rows * cols, bits);
    const auto blob = adc013::encode(values, bits);
    const auto scales = make_scales(rows * cols / group, 0.25f);
    const auto input = make_input(cols);
    const adc013::StreamConfig cfg{rows, cols, bits, group};
    const auto expected =
        adc013::matvec_reference(blob, rows, cols, scales, group, input, bits);

    adc013::SegmentedLayer layer(cfg, input);
    layer.append(blob); // all bytes, no scales
    CHECK(layer.completed_rows() == 0);
    CHECK(layer.metrics().accumulated_weights == 0);
    CHECK(layer.metrics().buffer_bytes == blob.size());
    CHECK(layer.metrics().peak_pending_bytes >= blob.size());

    for (std::size_t g = scales.size(); g-- > 0;)
        layer.receive_scale(g, scales[g]); // reverse order
    CHECK(layer.completed_rows() == rows);
    const auto output = layer.finish();
    CHECK(same_vector_bits(output, expected));

    // Interleaved arrival: one byte chunk and one group scale per step, with
    // group_size == cols so each step finalizes exactly one row.
    {
        constexpr std::size_t inter_group = cols; // 16 weights = one row
        const std::vector<float> inter_scales = make_scales(rows, 0.25f);
        const adc013::StreamConfig inter_cfg{rows, cols, bits, inter_group};
        const auto inter_expected = adc013::matvec_reference(
            blob, rows, cols, inter_scales, inter_group, input, bits);
        adc013::SegmentedLayer interleaved(inter_cfg, input);
        const std::size_t groups = rows;
        const std::size_t chunk = blob.size() / groups; // 6 bytes = 16*3 bits
        std::vector<std::pair<std::size_t, float>> log;
        for (std::size_t g = 0; g < groups; ++g) {
            interleaved.append(seg(blob, g * chunk, chunk));
            CHECK(interleaved.take_ready_rows().empty()); // scale g not yet in
            interleaved.receive_scale(g, inter_scales[g]);
            auto ready = interleaved.take_ready_rows();
            CHECK(ready.size() == 1);
            CHECK(ready[0].first == g);
            CHECK(same_float_bits(ready[0].second, inter_expected[g]));
            log.insert(log.end(), ready.begin(), ready.end());
        }
        CHECK(log.size() == rows);
        CHECK(same_vector_bits(interleaved.finish(), inter_expected));
    }
}

// Idempotent block redelivery and conflicting re-delivery.
void block_redelivery_and_conflicts() {
    constexpr std::size_t rows = 3, cols = 20, group = 10;
    constexpr unsigned bits = 5;
    const auto values = make_values(rows * cols, bits);
    const auto blob = adc013::encode(values, bits);
    const auto scales = make_scales(rows * cols / group, 0.25f);
    const auto input = make_input(cols);
    const adc013::StreamConfig cfg{rows, cols, bits, group};
    const auto expected =
        adc013::matvec_reference(blob, rows, cols, scales, group, input, bits);

    // Tile the 38-byte stream with four blocks at arbitrary boundaries.
    const std::vector<std::size_t> ends{5, 12, 30, blob.size()};
    adc013::SegmentedLayer layer(cfg, input);
    layer.set_scales(scales);
    std::vector<std::vector<std::uint8_t>> copies;
    std::size_t prev = 0;
    for (std::size_t b = 0; b < ends.size(); ++b) {
        const auto part = seg(blob, prev, ends[b] - prev);
        copies.emplace_back(part.begin(), part.end());
        layer.receive_block(100 + b, prev, part);
        prev = ends[b];
    }
    CHECK(layer.metrics().block_records == ends.size());
    CHECK(layer.take_ready_rows().size() == rows);

    // Re-deliver every block identically, twice for block 0.
    prev = 0;
    for (std::size_t b = 0; b < ends.size(); ++b) {
        layer.receive_block(100 + b, prev, copies[b]);
        prev = ends[b];
    }
    layer.receive_block(100, 0, copies[0]);
    CHECK(layer.metrics().duplicate_blocks == ends.size() + 1);
    CHECK(layer.take_ready_rows().empty()); // no re-accumulation
    CHECK(same_vector_bits(layer.finish(), expected));

    // Conflicting content for a known block id -> StreamConflict, session dead.
    adc013::SegmentedLayer bad(cfg, input);
    bad.set_scales(scales);
    const std::size_t first_len = ends[0];
    const auto first_part = seg(blob, 0, first_len);
    bad.receive_block(1, 0, first_part);
    auto tampered = std::vector<std::uint8_t>(first_part.begin(), first_part.end());
    tampered[0] = static_cast<std::uint8_t>(tampered[0] ^ 0xFFu);
    bool conflict = false;
    try {
        bad.receive_block(1, 0, tampered);
    } catch (const adc013::StreamConflict&) {
        conflict = true;
    }
    CHECK(conflict);
    CHECK(bad.state() == adc013::StreamState::Failed);
    CHECK(bad.metrics().conflict_events == 1);
    bool published = false;
    try {
        bad.finish();
    } catch (const adc013::StreamError&) {
        published = false;
    } catch (...) {
        published = true; // any other escape is also a failure of the contract
    }
    CHECK(!published);
    bool further = false;
    try {
        bad.append(seg(blob, 0, 1));
    } catch (const adc013::StreamError&) {
        further = true;
    }
    CHECK(further);

    // Same id with a different offset is also a conflict.
    adc013::SegmentedLayer bad_offset(cfg, input);
    bad_offset.set_scales(scales);
    bad_offset.receive_block(7, 0, first_part);
    conflict = false;
    try {
        bad_offset.receive_block(7, 1, first_part);
    } catch (const adc013::StreamConflict&) {
        conflict = true;
    }
    CHECK(conflict);

    // Conflicting scale redefinition.
    adc013::SegmentedLayer bad_scale(cfg, input);
    bad_scale.set_scales(scales);
    conflict = false;
    try {
        bad_scale.receive_scale(0, scales[0] + 1.0f);
    } catch (const adc013::StreamConflict&) {
        conflict = true;
    }
    CHECK(conflict);
    try {
        bad_scale.finish();
        CHECK(false);
    } catch (const adc013::StreamError&) {
        // expected
    }
}

// Truncation must block publication but must not poison the session; the
// missing tail can still arrive and complete the identical result.
void truncation_and_resume() {
    constexpr std::size_t rows = 2, cols = 16, group = 4;
    constexpr unsigned bits = 3;
    const auto values = make_values(rows * cols, bits);
    const auto blob = adc013::encode(values, bits);
    const auto scales = make_scales(rows * cols / group, 0.25f);
    const auto input = make_input(cols);
    const adc013::StreamConfig cfg{rows, cols, bits, group};
    const auto expected =
        adc013::matvec_reference(blob, rows, cols, scales, group, input, bits);

    // Byte-prefix truncation via append.
    {
        adc013::SegmentedLayer layer(cfg, input);
        layer.set_scales(scales);
        const std::size_t cut = blob.size() * 3 / 4;
        layer.append(seg(blob, 0, cut));
        bool truncated = false;
        try {
            layer.finish();
        } catch (const adc013::StreamTruncated&) {
            truncated = true;
        }
        CHECK(truncated);
        CHECK(layer.state() == adc013::StreamState::Receiving);
        layer.append(seg(blob, cut, blob.size() - cut));
        CHECK(same_vector_bits(layer.finish(), expected));
    }
    // Missing scales only.
    {
        adc013::SegmentedLayer layer(cfg, input);
        layer.append(blob);
        bool truncated = false;
        try {
            layer.finish();
        } catch (const adc013::StreamTruncated&) {
            truncated = true;
        }
        CHECK(truncated);
        layer.set_scales(scales);
        CHECK(same_vector_bits(layer.finish(), expected));
    }
    // Block stream missing its final block, then the block arrives.
    {
        adc013::SegmentedLayer layer(cfg, input);
        layer.set_scales(scales);
        const std::size_t mid = blob.size() * 2 / 3;
        layer.receive_block(1, 0, seg(blob, 0, mid));
        bool truncated = false;
        try {
            layer.finish();
        } catch (const adc013::StreamTruncated&) {
            truncated = true;
        }
        CHECK(truncated);
        layer.receive_block(2, mid, seg(blob, mid, blob.size() - mid));
        CHECK(same_vector_bits(layer.finish(), expected));
    }
}

// Non-finite decoded weight must be rejected and the session must not publish.
void nonfinite_rejection() {
    // 3-bit max positive value is 3; 3 * FLT_MAX is still non-finite.
    const auto blob = adc013::encode(std::vector<std::int8_t>{3}, 3);
    const std::vector<float> scales{std::numeric_limits<float>::max()};
    const std::vector<float> input{1.0f};
    const adc013::StreamConfig cfg{1, 1, 3, 1};
    adc013::SegmentedLayer layer(cfg, input);
    layer.set_scales(scales);
    bool overflow = false;
    try {
        layer.append(blob);
    } catch (const std::overflow_error&) {
        overflow = true;
    }
    CHECK(overflow);
    CHECK(layer.state() == adc013::StreamState::Failed);
    bool rejected = false;
    try {
        layer.finish();
    } catch (const adc013::StreamError&) {
        rejected = true;
    }
    CHECK(rejected);

    bool invalid_scale = false;
    try {
        adc013::SegmentedLayer probe(cfg, input);
        probe.receive_scale(0, std::numeric_limits<float>::infinity());
    } catch (const std::invalid_argument&) {
        invalid_scale = true;
    }
    CHECK(invalid_scale);
}

void config_validation() {
    const std::vector<float> input{1.0f, 2.0f};
    bool threw = false;
    try {
        adc013::SegmentedLayer layer(adc013::StreamConfig{2, 2, 9, 1}, input);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    CHECK(threw);
    threw = false;
    try {
        adc013::SegmentedLayer layer(adc013::StreamConfig{2, 2, 3, 0}, input);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    CHECK(threw);
    threw = false;
    try {
        adc013::SegmentedLayer layer(adc013::StreamConfig{2, 3, 3, 1}, input);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    CHECK(threw);
    adc013::SegmentedLayer layer(adc013::StreamConfig{1, 2, 3, 1}, input);
    threw = false;
    try {
        layer.receive_scale(5, 1.0f);
    } catch (const std::out_of_range&) {
        threw = true;
    }
    CHECK(threw);
}

// Scale blobs can themselves be segmented at group offsets, and a few
// protocol edge cases must behave.
void scale_blob_and_protocol_edges() {
    constexpr std::size_t rows = 3, cols = 11, group = 5; // count 33 -> 7 groups
    constexpr unsigned bits = 5;
    const auto values = make_values(rows * cols, bits);
    const auto blob = adc013::encode(values, bits);
    const auto scales = make_scales(7, 0.375f);
    const auto input = make_input(cols);
    const adc013::StreamConfig cfg{rows, cols, bits, group};
    const auto expected =
        adc013::matvec_reference(blob, rows, cols, scales, group, input, bits);

    // Deliver scales as three disjoint group-range blobs after all bytes.
    adc013::SegmentedLayer layer(cfg, input);
    layer.append(blob);
    layer.receive_scales(0, std::span<const float>(scales).subspan(0, 3));
    CHECK(layer.metrics().scales_received == 3);
    layer.receive_scales(3, std::span<const float>(scales).subspan(3, 2));
    CHECK(layer.metrics().scales_received == 5);
    layer.receive_scales(5, std::span<const float>(scales).subspan(5, 2));
    CHECK(layer.metrics().scales_received == 7);
    CHECK(same_vector_bits(layer.finish(), expected));
    // finish() is idempotent and keeps returning the published vector.
    CHECK(same_vector_bits(layer.finish(), expected));
    bool after_finish = false;
    try {
        layer.append(seg(blob, 0, 1));
    } catch (const adc013::StreamError&) {
        after_finish = true;
    }
    CHECK(after_finish);

    // A scale blob spanning past the group count is a range error.
    adc013::SegmentedLayer probe(cfg, input);
    bool range_error = false;
    try {
        probe.receive_scales(6, std::span<const float>(scales).subspan(6, 2));
    } catch (const std::out_of_range&) {
        range_error = true;
    }
    CHECK(range_error);

    // Appending more bytes than the shape/bits imply is a protocol failure.
    adc013::SegmentedLayer over(cfg, input);
    over.set_scales(scales);
    bool overshoot = false;
    try {
        over.append(blob);
        over.append(seg(blob, 0, 1));
    } catch (const adc013::StreamError&) {
        overshoot = true;
    }
    CHECK(overshoot);
    CHECK(over.state() == adc013::StreamState::Failed);
}

// The one-call segmented entry point must match the reference for every bit
// width and a couple of chunk sizes, and report metrics.
void convenience_driver_check() {
    for (unsigned bits : {3u, 4u, 5u, 8u}) {
        constexpr std::size_t rows = 4, cols = 37, group = 7;
        const auto values = make_values(rows * cols, bits);
        const auto blob = adc013::encode(values, bits);
        const auto scales = make_scales(rows * cols / group + 1, 0.25f);
        const auto input = make_input(cols);
        const auto expected =
            adc013::matvec_reference(blob, rows, cols, scales, group, input, bits);
        for (std::size_t chunk : {std::size_t{1}, std::size_t{5},
                                  std::size_t{64}, blob.size()}) {
            adc013::StreamMetrics metrics;
            const auto out = adc013::matvec_segmented_append(
                blob, rows, cols, scales, group, input, bits, chunk, &metrics);
            CHECK(same_vector_bits(out, expected));
            CHECK(metrics.accumulated_weights == rows * cols);
            CHECK(metrics.completed_rows == rows);
            CHECK(metrics.received_packed_bytes == blob.size());
        }
        bool zero_chunk = false;
        try {
            adc013::matvec_segmented_append(blob, rows, cols, scales, group,
                                             input, bits, 0);
        } catch (const std::invalid_argument&) {
            zero_chunk = true;
        }
        CHECK(zero_chunk);
    }
}

// Sliding-window pending state stays bounded by roughly one segment plus the
// reserved accumulators/scales when scales are ready and chunks are drained.
void pending_state_bounds() {
    constexpr std::size_t rows = 8, cols = 64, group = 32;
    constexpr unsigned bits = 5;
    const auto values = make_values(rows * cols, bits);
    const auto blob = adc013::encode(values, bits);
    const auto scales = make_scales(rows * cols / group, 0.125f);
    const auto input = make_input(cols);
    const adc013::StreamConfig cfg{rows, cols, bits, group};
    const auto expected =
        adc013::matvec_reference(blob, rows, cols, scales, group, input, bits);
    const std::size_t reference_staging =
        blob.size() + rows * cols * sizeof(float) + rows * sizeof(float) +
        scales.size() * sizeof(float);

    for (std::size_t chunk : {std::size_t{1}, std::size_t{7}, std::size_t{64}}) {
        adc013::SegmentedLayer layer(cfg, input);
        layer.set_scales(scales);
        for (auto end : fixed_ends(blob.size(), chunk)) {
            std::size_t prev = layer.metrics().received_packed_bytes;
            layer.append(seg(blob, prev, end - prev));
            (void)layer.take_ready_rows();
        }
        CHECK(same_vector_bits(layer.finish(), expected));
        const auto& m = layer.metrics();
        CHECK(m.accumulated_weights == rows * cols);
        CHECK(m.completed_rows == rows);
        CHECK(m.received_packed_bytes == blob.size());
        CHECK(m.peak_buffer_bytes <= chunk + 2);
        CHECK(m.peak_pending_bytes < reference_staging);
        std::cout << "chunk=" << chunk << " peak_buffer=" << m.peak_buffer_bytes
                  << "B peak_pending=" << m.peak_pending_bytes << "B"
                  << " reference_staging=" << reference_staging << "B"
                  << " ratio=" << static_cast<double>(m.peak_pending_bytes) /
                                       static_cast<double>(reference_staging)
                  << "\n";
    }

    // Unaligned input view (prefix byte before the encoded stream), as in the
    // boundary matrix of the original test suite.
    for (std::size_t prefix : {std::size_t{0}, std::size_t{1}, std::size_t{3}}) {
        std::vector<std::uint8_t> storage(prefix, 0xAA);
        storage.insert(storage.end(), blob.begin(), blob.end());
        const auto view = std::span<const std::uint8_t>(storage).subspan(prefix);
        adc013::SegmentedLayer layer(cfg, input);
        layer.set_scales(scales);
        for (auto end : fixed_ends(view.size(), 13)) {
            std::size_t prev = layer.metrics().received_packed_bytes;
            layer.append(view.subspan(prev, end - prev));
            (void)layer.take_ready_rows();
        }
        CHECK(same_vector_bits(layer.finish(), expected));
    }
}

} // namespace

int main() {
    std::mt19937_64 rng(0x5EED1234ABCDULL);

    cross_word_hand_cases();
    tail_group_cases();
    first_output_boundary();
    late_scales();
    block_redelivery_and_conflicts();
    truncation_and_resume();
    nonfinite_rejection();
    config_validation();
    scale_blob_and_protocol_edges();
    convenience_driver_check();
    pending_state_bounds();

    // Broad matrix: the prompt's 3/5-bit focus plus 4-bit and the codec's
    // full 2..8 range on a smaller shape set.
    const std::vector<std::pair<std::size_t, std::size_t>> shapes = {
        {1, 1}, {1, 13}, {1, 21}, {1, 24}, {1, 12}, {1, 14},
        {3, 13}, {7, 13}, {7, 32}, {8, 65}, {16, 17}};
    for (unsigned bits : {3u, 5u, 4u}) {
        for (auto [rows, cols] : shapes) {
            for (std::size_t group : {std::size_t{1}, std::size_t{7},
                                      std::size_t{32}}) {
                matrix_scenario(bits, rows, cols, group, rng);
            }
        }
    }
    for (unsigned bits : {2u, 6u, 8u})
        matrix_scenario(bits, 5, 17, 5, rng);
    // A group larger than the weight count: exactly one (partial) group.
    matrix_scenario(3, 2, 5, 64, rng);
    matrix_scenario(5, 1, 7, 32, rng);

    std::cout << "streaming segment suite passed: " << g_runs
              << " split scenarios, " << g_checks << " checks; "
                 "3/5-bit cross-word, tail groups, late scales, "
                 "redelivery/conflict/truncation verified\n";
    return 0;
}

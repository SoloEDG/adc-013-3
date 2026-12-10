#pragma once
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace adc013 {

// Configuration of one low-bit linear layer whose packed bitstream arrives
// in segments.  The packing convention is exactly the one produced by
// adc013::encode(): weight i occupies bits [i*bits, i*bits+bits) of the
// contiguous little-endian bitstream, and scale g applies to flat weight
// indices [g*group_size, min((g+1)*group_size, count)).
struct StreamConfig {
    std::size_t rows = 0;
    std::size_t cols = 0;
    unsigned bits = 4;          // 2..8, the task matrix focuses on 3 and 5
    std::size_t group_size = 0; // must be >= 1
};

// Base class for segmented-session failures.  StreamConflict poisons the
// session (terminal); StreamTruncated is a gate failure that may be resolved
// by feeding the missing tail and calling finish() again.
class StreamError : public std::runtime_error {
public:
    explicit StreamError(const std::string& message) : std::runtime_error(message) {}
};

// Same block id / scale group reused with different content or layout.
// The stream is ambiguous: the session is poisoned and no result is published.
class StreamConflict : public StreamError {
public:
    using StreamError::StreamError;
};

// finish() was called before every byte, every weight boundary and every
// scale group had provably arrived.  Feeding the missing tail later resumes
// the same session; truncation alone is not a conflict.
class StreamTruncated : public StreamError {
public:
    using StreamError::StreamError;
};

enum class StreamState { Receiving, Complete, Failed };

// Snapshot of receiver progress and retained pending state.  Byte counters
// refer to the packed code stream; pending bytes are the engine-owned state
// that has not yet been turned into row accumulators.
struct StreamMetrics {
    std::size_t total_weights = 0;
    std::size_t expected_packed_bytes = 0;
    std::size_t received_packed_bytes = 0;
    std::size_t accumulated_weights = 0;
    std::size_t scale_groups = 0;
    std::size_t scales_received = 0;
    std::size_t completed_rows = 0;
    std::size_t appended_chunks = 0;
    std::size_t block_records = 0;
    std::size_t duplicate_blocks = 0;
    std::size_t conflict_events = 0;
    std::size_t buffer_bytes = 0;
    std::size_t peak_buffer_bytes = 0;
    std::size_t peak_pending_bytes = 0;
};

// Incremental matvec receiver for a single request input vector.
//
// Safety model
// ------------
// * Weights are accumulated in flat index order (row-major), and every term
//   uses the same float decode and double summation order as
//   matvec_reference(), so a completed row is bit-identical to the reference
//   row even when every byte split is arbitrary.
// * A weight is only accumulated when (a) all bytes covering its bit field
//   are present in the contiguous received prefix and (b) its group scale has
//   arrived and is finite.  Fields crossing byte or 64-bit word boundaries are
//   handled by the same two-byte extraction as scalar()/bulk().
// * Consumed packed bytes are released through a sliding window; only a
//   carry of at most one/two bytes at the frontier plus the per-row double
//   accumulators, scale storage and a small block ledger remain pending.
// * Identified blocks can be redelivered: identical (id, offset, bytes) is
//   an idempotent no-op; the same id with different content raises
//   StreamConflict and moves the session to Failed.
// * finish() is the only full-layer publication point.  It requires the exact
//   expected byte count, every accumulated weight and every scale; otherwise
//   it raises StreamTruncated and returns nothing.
//
// The object is single-threaded; concurrent requests should each own a
// SegmentedLayer (LayerService already owns immutable complete layers).
class SegmentedLayer {
public:
    SegmentedLayer(StreamConfig config, std::span<const float> input);

    // Feed the next in-order piece of the packed byte stream.  Pieces may be
    // cut at arbitrary byte boundaries; this is the id-less exactly-once
    // path.  Each call drives pump() automatically.
    void append(std::span<const std::uint8_t> chunk);

    // Feed an identified block of the stream at its absolute byte offset.
    // New blocks must continue the contiguous frontier (offset == bytes
    // received so far).  Retransmissions reuse block_id and are deduplicated
    // by offset/length and a 64-bit content fingerprint; conflicting reuse
    // throws StreamConflict.
    void receive_block(std::uint64_t block_id, std::size_t offset,
                       std::span<const std::uint8_t> data);

    // Scale channels.  Scales use the same group indexing as the reference
    // (scales[i / group_size]); they may arrive before or after weight bytes
    // and in any group order.
    void set_scales(std::span<const float> scales);
    void receive_scale(std::size_t group, float scale);
    void receive_scales(std::size_t group_offset, std::span<const float> scales);

    // Advance every weight that is currently provably complete.  Called by the
    // ingest APIs; exposed for drivers that want explicit pumping.  Returns
    // the number of rows finalized by this call.
    std::size_t pump();

    // Drain rows finalized since the previous drain, in ascending row order.
    // Each value is already the exact reference result for that row.
    std::vector<std::pair<std::size_t, float>> take_ready_rows();

    // Authoritative full result.  Throws StreamTruncated/StreamConflict (or
    // the decode exception) when the session cannot be published.
    std::vector<float> finish();

    StreamState state() const noexcept { return state_; }
    std::size_t completed_rows() const noexcept { return completed_rows_; }
    const StreamMetrics& metrics() const noexcept { return metrics_; }

private:
    struct BlockRecord {
        std::size_t offset;
        std::size_t length;
        std::uint64_t digest;
    };

    void validate_config();
    void ensure_active() const;
    void sample_peak();
    void compact_window();
    static std::uint64_t fingerprint(std::span<const std::uint8_t> data);

    StreamConfig config_;
    std::size_t rows_;
    std::size_t cols_;
    std::size_t count_;
    unsigned bits_;
    std::size_t group_size_;
    std::size_t scale_groups_;
    std::size_t expected_bytes_;

    std::span<const float> input_;

    std::vector<std::uint8_t> window_; // retained packed bytes [base_, write_end_)
    std::size_t base_ = 0;             // absolute stream offset of window_[0]
    std::size_t write_end_ = 0;        // absolute exclusive end of contiguous prefix

    std::vector<float> scales_;
    std::vector<std::uint8_t> scale_present_;

    std::vector<double> row_sum_;
    std::vector<std::pair<std::size_t, float>> ready_;

    std::unordered_map<std::uint64_t, BlockRecord> block_ledger_;

    std::size_t next_weight_ = 0;
    std::size_t completed_rows_ = 0;
    StreamState state_ = StreamState::Receiving;
    StreamMetrics metrics_;
};

// One-call segmented driver: feed the complete packed blob through a
// SegmentedLayer in fixed-size append chunks (scales available up front) and
// return the published layer output.  For chunk_bytes == packed.size() this
// is the segmented equivalent of matvec_reference(); for any smaller value
// the final result is bit-identical by construction.  When metrics_out is
// non-null it receives the final progress/pending-state snapshot.
std::vector<float> matvec_segmented_append(
    std::span<const std::uint8_t> packed, std::size_t rows, std::size_t cols,
    std::span<const float> scales, std::size_t group_size,
    std::span<const float> input, unsigned bits, std::size_t chunk_bytes,
    StreamMetrics* metrics_out = nullptr);

} // namespace adc013

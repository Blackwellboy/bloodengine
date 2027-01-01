/* Compressed-Tensors integer weights: how .weight_scale and .weight_zero_point cover a matrix.
 *
 * There is one scale for the tensor ([1]), one per row ([N, 1]) or one per group ([N, K/group], rounded up).
 * Stored codes are value + 2^(bits-1), and weight = (value - zero point) * scale. Zero points are
 * int8 in the shape of the scales, or packed down the rows the way the weights are packed along them. */
#ifndef BE_CT_SCALES_H
#define BE_CT_SCALES_H

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

struct BeCtScales {
    uint64_t rows = 1, cols = 1; // Of the scale table.
    uint32_t gs = 0;             // Weights per scale. 0: one scale covers the whole row.
    uint32_t bits = 0;
    bool packed = false;
    std::vector<uint8_t> zero;   // Raw .weight_zero_point, empty if there is none.

    /* The group size to keep for `width` columns from column `first` on. The fast kernels stop at 128, so larger groups
     * are split, and so are those that don't fit the part. */
    uint32_t kept_group(uint32_t width, uint32_t first = 0) const {
        const uint32_t both = width | first;
        return std::min(std::min(gs ? gs : 128u, 128u), both & (~both + 1u));
    }
    uint64_t index(uint64_t row, uint64_t column) const {
        return (rows > 1u ? row : 0u) * cols + (gs ? column / gs : 0u);
    }
    /* The bias that turns a stored code into a weight: code * scale + bias. It takes the scale as it is kept, in BF16,
     * so that the rounding of the scale doesn't shift the whole group. */
    float bias(uint64_t row, uint64_t column, uint16_t scale_bf16) const {
        const uint32_t wide = static_cast<uint32_t>(scale_bf16) << 16u;
        float scale = 0.0f;
        memcpy(&scale, &wide, 4);
        const int32_t offset = 1 << (bits - 1u);
        int32_t z = 0;
        if (!zero.empty() && !packed) {
            z = reinterpret_cast<const int8_t*>(zero.data())[index(row, column)];
        } else if (!zero.empty()) {
            uint32_t lo = 0, hi = 0;
            const uint64_t bit = (rows > 1u ? row : 0u) * bits, sh = bit % 32u, at = bit / 32u * cols + (gs ? column / gs : 0u);
            memcpy(&lo, zero.data() + at * 4u, 4);
            if (sh + bits > 32u) memcpy(&hi, zero.data() + (at + cols) * 4u, 4);
            z = static_cast<int32_t>((((static_cast<uint64_t>(hi) << 32u) | lo) >> sh) & ((1u << bits) - 1u)) - offset;
        }
        return static_cast<float>(-(offset + z)) * scale;
    }
};

/* Returns nullptr, or why the tables can't be used. zero is the raw .weight_zero_point and order the raw
 * .weight_g_idx, both empty if the file has none. */
inline const char* be_ct_scales(const std::vector<uint64_t>& shape, uint64_t file_rows, uint32_t K, uint32_t bits,
                                const std::string& zero_dtype, std::vector<uint8_t> zero,
                                const std::string& order_dtype, const std::vector<uint8_t>& order, BeCtScales& out) {
    uint64_t count = 1u;
    for (uint64_t d : shape) count *= d;
    out = BeCtScales{};
    out.bits = bits;
    out.rows = (count > 1u) ? file_rows : 1u;
    if (!count || !K || !out.rows || count % out.rows || (out.rows > 1u && shape[0] != out.rows))
        return "the scales don't fit the weight";
    out.cols = count / out.rows;
    if (out.cols > 1u) {
        // The last group may be shorter, so only one power of two gives this many groups.
        out.gs = 1u;
        while (out.gs < K && (K - 1u) / out.gs + 1u > out.cols) out.gs *= 2u;
        if ((K - 1u) / out.gs + 1u != out.cols) return "the number of scales fits no group size that is a power of two";
        // Activation ordering can spread a group over the row. -1 means it didn't.
        const size_t elem = (order_dtype == "I64") ? 8u : 4u;
        if (!order.empty() && order.size() != K * elem) return "unexpected group order";
        bool moved = false, unused = false;
        for (uint32_t k = 0; !order.empty() && k < K; ++k) {
            int32_t g = 0;
            memcpy(&g, order.data() + k * elem, 4);
            unused |= (g == -1);
            moved |= (g != static_cast<int32_t>(k / out.gs));
        }
        if (moved && !unused) return "groups reordered by activation aren't supported";
    }
    out.packed = (zero_dtype == "I32");
    const uint64_t need = out.packed ? (out.rows * bits + 31u) / 32u * out.cols * 4u : count;
    if (!zero.empty() && ((!out.packed && zero_dtype != "I8") || zero.size() != need)) return "unexpected zero points";
    out.zero = std::move(zero);
    return nullptr;
}

#endif

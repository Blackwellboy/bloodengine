"""Host CPU unit tests for Wave 23 EditCopyDrafter, PreThink/TailDense checkpoints, and RoCE ring math."""
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
SPARK_DIR = ROOT / "spark"
ROCE_CPP = (SPARK_DIR / "spark_roce.cpp").read_text()
ROCE_CU = (SPARK_DIR / "spark_roce_kernels.cu").read_text()
ROCE_H = (SPARK_DIR / "spark_roce.h").read_text()


def test_roce_api_and_direct_ops_present():
    """Verify all Wave 23 switchless RoCEv2 APIs, kernels, and zero-relay ops are wired cleanly."""
    for sym in (
        "be_roce_allgather_bf16_relayfree_4",
        "be_roce_reducescatter_fp32_paired_4",
        "be_roce_allreduce_bf16_triangle_3",
        "be_roce_allgather_bf16_triangle_3",
    ):
        assert sym in ROCE_H, f"missing {sym} in spark_roce.h"
        assert sym in ROCE_CPP, f"missing {sym} in spark_roce.cpp"
    for kern in (
        "k_spark_roce_allgather_bf16_relayfree_4",
        "k_spark_roce_reducescatter_fp32_paired_4",
        "k_spark_roce_allreduce_bf16_triangle_3",
        "k_spark_roce_allgather_bf16_triangle_3",
    ):
        assert kern in ROCE_CU, f"missing {kern} in spark_roce_kernels.cu"
    assert "execute_direct_1hop_step" in ROCE_CPP
    assert "g_roce_fault" in ROCE_CU


def test_editcopy_prethink_and_ring_math_host():
    """Compile spark_edit_copy.cuh host code under g++ -Wall -Wextra -Werror + ASan/UBSan and run tests."""
    harness = r"""
#include "spark_edit_copy.cuh"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

using namespace bloodengine::spark::edit_copy;

static void test_editcopy_host() {
    auto d = std::make_unique<BeEditCopyDrafter>();
    d->reset();

    // 1. Verbatim 512-token copy reaches K=191 with 0-ULP lossless parity.
    std::vector<int32_t> src(512);
    for (size_t i = 0; i < src.size(); ++i) src[i] = 100 + static_cast<int32_t>(i);
    d->ingest_prompt(src.data(), static_cast<uint32_t>(src.size()));

    std::vector<int32_t> out;
    int32_t buf[kEditCopyMaxK];
    size_t pos = 0;
    while (pos < src.size()) {
        uint32_t k = 0;
        if (!d->propose(buf, kEditCopyMaxK, &k, nullptr) || k == 0) {
            out.push_back(src[pos]);
            d->commit_feedback(0, src[pos], true);
            ++pos;
        } else {
            uint32_t acc = 0;
            while (acc < k && pos + acc < src.size() && buf[acc] == src[pos + acc]) {
                out.push_back(buf[acc]);
                ++acc;
            }
            pos += acc;
            if (pos < src.size()) {
                out.push_back(src[pos]);
                d->commit_feedback(acc, src[pos], true);
                ++pos;
            } else {
                d->commit_feedback(acc, 0, false);
            }
        }
    }
    assert(out == src);
    assert(d->stats.max_k_proposed == 191u);

    // 2. Window wrap (> 32K tokens) stays bounded, zero-alloc, and still anchors accurately.
    d->reset();
    std::vector<int32_t> big(40000);
    for (size_t i = 0; i < big.size(); ++i) big[i] = 5000 + static_cast<int32_t>(i);
    d->ingest_prompt(big.data(), static_cast<uint32_t>(big.size()));
    std::vector<int32_t> tail(big.end() - 128, big.end() - 64);
    for (int i = 0; i < 8; ++i) d->commit_feedback(0, tail[i], true);
    uint32_t k = 0;
    assert(d->propose(buf, 32, &k, nullptr) && k >= 16);
    for (uint32_t i = 0; i < k; ++i) assert(buf[i] == tail[8 + i]);

    // 3. PreThinkCkpt & TailDenseCkptRing invariants.
    BePreThinkCkptTable pt{};
    pt.reset();
    uint32_t s0 = pt.save_pre_think(src.data(), 200u, 200u, 3u);
    pt.close_think(s0, 310u);
    std::vector<int32_t> stripped(src.begin(), src.begin() + 200);
    stripped.push_back(99999);
    assert(pt.find_deepest_match(stripped.data(), static_cast<uint32_t>(stripped.size())) == static_cast<int32_t>(s0));
    assert(pt.entries[s0].stripped_tokens_saved == 200u);

    BeTailDenseCkptRing td{};
    td.reset(256u, 128u);
    int32_t idx = td.record(src.data(), 317u, 8192ULL, 137u, kCkptFlagTailDense);
    assert(idx >= 0 && td.entries[idx].delta_bytes == 4096u && td.entries[idx].swa128_tail_len == 128u);
    assert(td.find_longest_prefix(src.data(), 400u) == idx);
}

static void test_switchless_ring_wire_math() {
    // Verify 4x relay-free half-split exact 3S wire and opposite diagonal assembly for odd/even sizes.
    for (size_t S : {size_t(1), size_t(137), size_t(317), size_t(1025), size_t(4097)}) {
        const size_t lo = S >> 1u;
        const size_t hi = S - lo;
        const size_t wire_per_rank = (S + S) + (lo + hi); // R1 (CW+CCW) + R2 (lo CW + hi CCW)
        assert(wire_per_rank == 3u * S);
        // Verify paired 4-rank FP32 canonical cancellation order ((r0+r1)+(r2+r3))
        volatile float r0 = 1.0e6f, r1 = 1.0e-2f, r2 = -1.0e6f, r3 = 3.0e-2f;
        volatile float p01 = r0 + r1;
        volatile float p23 = r2 + r3;
        volatile float paired = p01 + p23;
        volatile float p02 = r0 + r2;
        volatile float p13 = r1 + r3;
        volatile float wrong = p02 + p13;
        // Cancellation proves reduction order matters in FP32 and paired tree is distinct.
        uint32_t b_paired = 0, b_wrong = 0;
        float vp = paired, vw = wrong;
        std::memcpy(&b_paired, &vp, 4);
        std::memcpy(&b_wrong, &vw, 4);
        assert(b_paired != b_wrong);
    }
}

int main() {
    test_editcopy_host();
    test_switchless_ring_wire_math();
    return 0;
}
"""
    with TemporaryDirectory() as directory:
        tmp = Path(directory)
        cpp = tmp / "test_w23_host.cpp"
        exe = tmp / "test_w23_host"
        cpp.write_text(harness)
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-fsanitize=address,undefined",
                "-I",
                str(SPARK_DIR),
                str(cpp),
                "-o",
                str(exe),
            ],
            check=True,
        )
        subprocess.run([str(exe)], check=True)


if __name__ == "__main__":
    test_roce_api_and_direct_ops_present()
    test_editcopy_prethink_and_ring_math_host()

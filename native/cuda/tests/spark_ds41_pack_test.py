"""Host unit tests for DS41JHT1 rank-pack header/TOC parsing, bounds validation,
Engram hash metadata extraction, and balanced-I vs legacy H128 TP1/TP2/TP4 invariants."""
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

spark = Path(__file__).resolve().parents[1] / "spark"

cpp = r"""
#include "spark_ds41_pack.cuh"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

using namespace bloodengine::spark::ds41_pack;

static void write_synthetic_pack(
    const std::string& path,
    uint32_t rank,
    uint32_t world_size,
    uint32_t flags,
    bool include_engram_meta,
    bool corrupt_entry_bounds = false)
{
    std::vector<BeDs41PackEntry> entries;
    std::vector<uint8_t> payload;

    auto append_tensor = [&](const char* name, BeDs41PackDType dt, BeDs41PackSection sec,
                             const std::vector<uint64_t>& shape, const void* data, size_t nbytes) {
        const size_t aligned_off = (payload.size() + 255ULL) & ~255ULL;
        payload.resize(aligned_off + nbytes, 0u);
        if (nbytes > 0 && data != nullptr) {
            std::memcpy(payload.data() + aligned_off, data, nbytes);
        }
        BeDs41PackEntry e{};
        std::snprintf(e.name, sizeof(e.name), "%s", name);
        e.dtype   = static_cast<uint32_t>(dt);
        e.section = static_cast<uint32_t>(sec);
        e.ndim    = static_cast<uint32_t>(shape.size());
        for (size_t i = 0; i < shape.size() && i < 4u; ++i) e.shape[i] = shape[i];
        e.offset  = aligned_off;
        e.nbytes  = nbytes;
        entries.push_back(e);
    };

    const uint16_t dummy_bf16[32] = {0x3f80u};
    append_tensor("norm.weight", BeDs41PackDType::BF16, BeDs41PackSection::MhcNorms,
                  {32ULL}, dummy_bf16, sizeof(dummy_bf16));

    if (include_engram_meta) {
        int32_t tmap[16];
        for (int i = 0; i < 16; ++i) tmap[i] = (i * 7 + 3) % 16;
        append_tensor("engram_aux.token_map", BeDs41PackDType::I32, BeDs41PackSection::EngramMeta,
                      {16ULL}, tmap, sizeof(tmap));
        int64_t pad = 128000;
        append_tensor("engram_aux.pad_id", BeDs41PackDType::I64, BeDs41PackSection::EngramMeta,
                      {1ULL}, &pad, sizeof(pad));
        int64_t mults[2][4]{};
        int64_t primes[2][24]{};
        int64_t offs[2][24]{};
        for (int li = 0; li < 2; ++li) {
            mults[li][0] = 11 + li; mults[li][1] = 13 + li;
            mults[li][2] = 17 + li; mults[li][3] = 19 + li;
            for (int k = 0; k < 24; ++k) {
                primes[li][k] = 100003 + li * 1000 + k * 2;
                offs[li][k]   = static_cast<int64_t>(k) * 512;
            }
        }
        append_tensor("engram_aux.multipliers", BeDs41PackDType::I64, BeDs41PackSection::EngramMeta,
                      {2ULL, 4ULL}, mults, sizeof(mults));
        append_tensor("engram_aux.primes", BeDs41PackDType::I64, BeDs41PackSection::EngramMeta,
                      {2ULL, 24ULL}, primes, sizeof(primes));
        append_tensor("engram_aux.offsets", BeDs41PackDType::I64, BeDs41PackSection::EngramMeta,
                      {2ULL, 24ULL}, offs, sizeof(offs));
    }

    if (corrupt_entry_bounds && !entries.empty()) {
        entries.back().nbytes = payload.size() + 4096ULL;
    }

    const uint64_t toc_offset  = sizeof(BeDs41PackHeader);
    const uint64_t toc_bytes   = static_cast<uint64_t>(entries.size()) * sizeof(BeDs41PackEntry);
    const uint64_t data_offset = (toc_offset + toc_bytes + kPackPageAlign - 1ULL) & ~(kPackPageAlign - 1ULL);
    const uint64_t data_bytes  = (payload.size() + kPackPageAlign - 1ULL) & ~(kPackPageAlign - 1ULL);
    payload.resize(static_cast<size_t>(data_bytes), 0u);

    BeDs41PackHeader hdr{};
    std::memcpy(hdr.magic, kPackMagic, 8u);
    hdr.version          = kPackVersion;
    hdr.rank             = rank;
    hdr.world_size       = world_size;
    hdr.num_entries      = static_cast<uint32_t>(entries.size());
    hdr.embed_bits       = 16u;
    hdr.head_bits        = 16u;
    hdr.has_dspark       = 1u;
    hdr.has_vision       = (rank == 0u) ? 1u : 0u;
    hdr.dspark_noise_id  = 128799u;
    hdr.flags            = flags;
    hdr.toc_offset       = toc_offset;
    hdr.data_offset      = data_offset;
    hdr.data_bytes       = data_bytes;
    hdr.total_file_bytes = data_offset + data_bytes;

    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    assert(ofs.good());
    ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    ofs.write(reinterpret_cast<const char*>(entries.data()), static_cast<std::streamsize>(toc_bytes));
    const std::vector<uint8_t> pad_buf(static_cast<size_t>(data_offset - (toc_offset + toc_bytes)), 0u);
    if (!pad_buf.empty()) ofs.write(reinterpret_cast<const char*>(pad_buf.data()), static_cast<std::streamsize>(pad_buf.size()));
    ofs.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
    ofs.close();
    assert(ofs.good());
}

int main(int argc, char** argv) {
    assert(argc == 2);
    const std::string dir(argv[1]);

    /* 1. Balanced-I vs Legacy H128 TP1/TP2/TP4 invariants (including odd unaligned dims) */
    {
        uint32_t st = 0u, len = 0u;
        assert(be_ds41_pack_compute_inter_slice(2304u, 0u, 1u, kPackFlagBalancedInter, st, len));
        assert(st == 0u && len == 2304u);

        /* TP=4 Balanced: 576 / 576 / 576 / 576 */
        uint32_t sum_bal = 0u;
        for (uint32_t r = 0u; r < 4u; ++r) {
            assert(be_ds41_pack_compute_inter_slice(2304u, r, 4u, kPackFlagBalancedInter, st, len));
            assert(st == r * 576u && len == 576u);
            sum_bal += len;
        }
        assert(sum_bal == 2304u);

        /* TP=4 Legacy H128: 640 / 640 / 512 / 512 */
        const uint32_t exp_st[4]  = {0u, 640u, 1280u, 1792u};
        const uint32_t exp_len[4] = {640u, 640u, 512u, 512u};
        uint32_t sum_leg = 0u;
        for (uint32_t r = 0u; r < 4u; ++r) {
            assert(be_ds41_pack_compute_inter_slice(2304u, r, 4u, 0u, st, len));
            assert(st == exp_st[r] && len == exp_len[r]);
            sum_leg += len;
        }
        assert(sum_leg == 2304u);

        /* TP=2 Balanced & Legacy: 1152 / 1152 */
        for (uint32_t fl : {0u, kPackFlagBalancedInter}) {
            assert(be_ds41_pack_compute_inter_slice(2304u, 0u, 2u, fl, st, len) && st == 0u && len == 1152u);
            assert(be_ds41_pack_compute_inter_slice(2304u, 1u, 2u, fl, st, len) && st == 1152u && len == 1152u);
        }

        /* Odd / non-multiple-of-32/64 dimensions: TP1 succeeds, indivisible TP4 fails cleanly */
        for (uint32_t odd : {137u, 317u, 1025u}) {
            assert(be_ds41_pack_compute_inter_slice(odd, 0u, 1u, kPackFlagBalancedInter, st, len));
            assert(st == 0u && len == odd);
            assert(!be_ds41_pack_compute_inter_slice(odd, 0u, 4u, kPackFlagBalancedInter, st, len));
        }
        assert(!be_ds41_pack_compute_inter_slice(2304u, 4u, 4u, kPackFlagBalancedInter, st, len));
        assert(!be_ds41_pack_compute_inter_slice(0u, 0u, 1u, kPackFlagBalancedInter, st, len));
    }

    /* 2. Header validation edge cases */
    {
        BeDs41PackHeader h{};
        std::memcpy(h.magic, kPackMagic, 8u);
        h.version          = kPackVersion;
        h.rank             = 2u;
        h.world_size       = 4u;
        h.num_entries      = 2u;
        h.toc_offset       = sizeof(BeDs41PackHeader);
        h.data_offset      = 4096ULL;
        h.data_bytes       = 4096ULL;
        h.total_file_bytes = 8192ULL;
        std::string err;
        assert(be_ds41_pack_validate_header(h, 8192ULL, &err));

        BeDs41PackHeader bad = h;
        bad.magic[0] = 'X';
        assert(!be_ds41_pack_validate_header(bad, 8192ULL, &err));

        bad = h;
        bad.version = 99u;
        assert(!be_ds41_pack_validate_header(bad, 8192ULL, &err));

        bad = h;
        bad.rank = 4u;
        assert(!be_ds41_pack_validate_header(bad, 8192ULL, &err));

        bad = h;
        bad.data_offset = 4097ULL; /* not 4K aligned */
        assert(!be_ds41_pack_validate_header(bad, 8192ULL, &err));

        assert(!be_ds41_pack_validate_header(h, 8191ULL, &err)); /* truncated */
    }

    /* 3. End-to-end synthetic rank0.ds41j & rank3.ds41j detect + parse + Engram meta */
    const std::string p0 = dir + "/rank0.ds41j";
    const std::string p3 = dir + "/rank3.ds41j";
    write_synthetic_pack(p0, 0u, 4u, kPackFlagBalancedInter, true);
    write_synthetic_pack(p3, 3u, 4u, kPackFlagBalancedInter, false);

    std::string detected;
    assert(be_ds41_pack_detect(dir, 0u, 4u, detected) && detected == p0);
    assert(be_ds41_pack_detect(dir, 3u, 4u, detected) && detected == p3);
    assert(!be_ds41_pack_detect(dir, 0u, 2u, detected)); /* wrong world_size */
    assert(!be_ds41_pack_detect(dir, 1u, 4u, detected)); /* missing rank1 */

    BeDs41PackHeader hdr{};
    std::vector<BeDs41PackEntry> entries;
    BeDs41PackEngramMeta emeta{};
    std::string err;
    assert(be_ds41_pack_parse_header_and_toc(p0, hdr, entries, &emeta, &err));
    assert(hdr.rank == 0u && hdr.world_size == 4u && hdr.dspark_noise_id == 128799u);
    assert((hdr.flags & kPackFlagBalancedInter) != 0u);
    assert(entries.size() == 6u);
    assert(emeta.valid);
    assert(emeta.pad_id == 128000);
    assert(emeta.token_map.size() == 16u && emeta.token_map[0] == 3 && emeta.token_map[1] == 10);
    assert(emeta.multipliers[0][0] == 11 && emeta.multipliers[1][3] == 20);
    assert(emeta.primes[0][0] == 100003 && emeta.primes[1][23] == 101049);
    assert(emeta.offsets[0][5] == 2560 && emeta.offsets[1][23] == 23 * 512);

    /* 4. Reject corrupt TOC entry exceeding data_bytes */
    const std::string pbad = dir + "/rank2.ds41j";
    write_synthetic_pack(pbad, 2u, 4u, kPackFlagBalancedInter, false, /*corrupt_entry_bounds=*/true);
    assert(!be_ds41_pack_parse_header_and_toc(pbad, hdr, entries, nullptr, &err));

    std::printf("spark_ds41_pack_test: ALL PASS\n");
    return 0;
}
"""

with TemporaryDirectory() as tmp:
    src = Path(tmp) / "pack_test.cpp"
    exe = Path(tmp) / "pack_test"
    src.write_text(cpp)
    subprocess.run(
        ["c++", "-std=c++17", "-Wall", "-Wextra", "-Werror", f"-I{spark}", str(src), "-o", str(exe)],
        check=True,
    )
    subprocess.run([str(exe), tmp], check=True)

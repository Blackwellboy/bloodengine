/*
 * spark_roce_bench.cpp — Live 2/3/4-node ConnectX-7 RoCEv2 lock-free 2-WR trailer-poll &
 *                        1-launch PDL mega-fused AllReduce+Residual+RMSNorm(+MXFP8) benchmark.
 *
 * Usage:
 *   Rank 0:      ./be_roce_bench 0 <port> - [world_size=2] [max_mb=16]
 *   Rank 1..W-1: ./be_roce_bench <rank> <port> <rank0_host> [world_size=2] [max_mb=16]
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "bloodengine_abi.h"
#include "spark_roce.h"

static void format_ipv4(uint32_t ip, char out[32]) {
    snprintf(out, 32, "%u.%u.%u.%u",
             (ip >> 24) & 0xFFu, (ip >> 16) & 0xFFu, (ip >> 8) & 0xFFu, ip & 0xFFu);
}

int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr,
                "Usage: %s <rank:0..3> <port> [rank0_host|-] [world_size:2|3|4] [max_mb:1..64]\n",
                argv[0]);
        return 2;
    }

    be_roce_nic_info_t nics[8]{};
    uint32_t nic_cnt = 0;
    if (be_roce_autodiscover(nics, 8, &nic_cnt) == BE_OK) {
        printf("[be_roce_autodiscover] active_rocev2_hcas=%u\n", nic_cnt);
        for (uint32_t i = 0; i < nic_cnt && i < 8; ++i) {
            char ip_s[32];
            format_ipv4(nics[i].ipv4_addr, ip_s);
            printf("  hca[%u]=%s netdev=%s ip=%s/24 gid_idx=%u mtu=%u speed=%uGbE\n",
                   i, nics[i].hca_name, nics[i].netdev_name, ip_s,
                   nics[i].gid_index, nics[i].active_mtu, nics[i].link_speed_gbps);
        }
    }

    const uint32_t rank       = static_cast<uint32_t>(atoi(argv[1]));
    const uint32_t port       = static_cast<uint32_t>(atoi(argv[2]));
    const char*    peer_arg   = (argc >= 4 && strcmp(argv[3], "-") != 0) ? argv[3] : nullptr;
    const uint32_t world_size = (argc >= 5) ? static_cast<uint32_t>(atoi(argv[4])) : 2u;
    const size_t   max_mb     = (argc >= 6) ? static_cast<size_t>(atoi(argv[5])) : 16ULL;

    be_roce_config_t cfg{};
    cfg.rank               = rank;
    cfg.world_size         = world_size;
    cfg.mtu_bytes          = 4096;
    cfg.enable_inline_rdma = 1;
    cfg.bootstrap_port     = port;
    cfg.peer_host          = peer_arg;
    cfg.max_msg_bytes      = max_mb << 20;

    be_roce_stats_t st{};
    be_roce_bench_point_t pts[8]{};
    uint32_t n_pts = 0;
    int32_t rc = be_roce_selftest_cluster(&cfg, &st, pts, 8, &n_pts);

    printf("SUMMARY rank=%u/%u rc=%d rails=%u mtu=%u inline=%uB small_14KB_ar=%.2f us "
           "large_ar_bus=%.2f GB/s mxfp8_rs=%.2f GB/s max_ulp_err=%.9g\n",
           cfg.rank, cfg.world_size, rc, st.active_rails, st.negotiated_mtu, st.max_inline_bytes,
           st.small_ar_us, st.large_ar_gbps, st.mxfp8_rs_gbps, st.max_ulp_err);

    for (uint32_t i = 0; i < n_pts; ++i) {
        const auto& p = pts[i];
        printf("  POINT bytes=%8zu (%6.2f KB) | AR=%8.2f us | alg=%6.2f GB/s | bus=%6.2f GB/s | "
               "wire=%6.2f GB/s | FusedAR+Res+RMSNorm=%7.2f us | FusedAR+Res+RMSNorm+MXFP8=%7.2f us | ulp=%.9g\n",
               p.payload_bytes, static_cast<double>(p.payload_bytes) / 1024.0,
               p.ar_lat_us, p.ar_alg_gbps, p.ar_bus_gbps, p.ar_ring_wire_gbps,
               p.fused_rmsnorm_us, p.fused_fp8_us, p.max_ulp_err);
    }
    fflush(stdout);
    return (rc == BE_OK && st.max_ulp_err == 0.0) ? 0 : 1;
}

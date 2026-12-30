/*
 * spark_roce_bench.cpp — Live 2-node ConnectX-7 RoCEv2 TP=2 selftest & bandwidth benchmark.
 *
 * Usage:
 *   Rank 0: ./be_roce_bench 0 <port>
 *   Rank 1: ./be_roce_bench 1 <port> <rank0_ip>
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "bloodengine_abi.h"
#include "spark_roce.h"

int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <rank:0|1> <port> [rank0_host]\n", argv[0]);
        return 2;
    }
    be_roce_config_t cfg{};
    cfg.rank = static_cast<uint32_t>(atoi(argv[1]));
    cfg.world_size = 2;
    cfg.mtu_bytes = 4096;
    cfg.enable_inline_rdma = 1;
    cfg.bootstrap_port = static_cast<uint32_t>(atoi(argv[2]));
    cfg.peer_host = (argc >= 4) ? argv[3] : nullptr;
    cfg.max_msg_bytes = 16ULL << 20;

    be_roce_stats_t st{};
    int32_t rc = be_roce_selftest_tp2(&cfg, &st);
    printf("rank=%u rc=%d rails=%u mtu=%u inline=%uB small_16KB_ar=%.2f us large_8MB_ar=%.2f GB/s mxfp8_rs=%.2f GB/s max_ulp_err=%.9g\n",
           cfg.rank, rc, st.active_rails, st.negotiated_mtu, st.max_inline_bytes,
           st.small_ar_us, st.large_ar_gbps, st.mxfp8_rs_gbps, st.max_ulp_err);
    return (rc == BE_OK && st.max_ulp_err == 0.0) ? 0 : 1;
}

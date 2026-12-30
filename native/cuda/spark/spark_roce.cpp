/*
 * spark_roce.cpp — Dual-rail ConnectX-7 200GbE/400GbE RoCEv2 collective transport for DGX Spark.
 *
 * Automatically discovers active RoCEv2 HCAs, pairs direct rails by matching /24 IPv4 subnets
 * over a brief TCP rendezvous, allocates lock-free Thread Domain RC QPs with 512B/256B inline
 * support, registers pinned CUDA UMA buffers (`cudaHostAllocMapped`), and stripes messages across
 * all paired rails simultaneously with 0-ULP deterministic FP32 rank-ordered reduction.
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#include "spark_roce.h"
#include "bloodengine_abi.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <arpa/inet.h>
#include <dirent.h>
#include <ifaddrs.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>

#if defined(__linux__) && defined(__has_include)
#if __has_include(<infiniband/verbs.h>)
#define BE_HAS_IBVERBS 1
#include <infiniband/verbs.h>
#endif
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

extern "C" {
void be_roce_launch_stage_to_nic(void* dst_nic, const void* src_gpu, size_t nbytes, cudaStream_t stream);
void be_roce_launch_copy_from_nic(void* dst_gpu, const void* src_nic, size_t nbytes, cudaStream_t stream);
void be_roce_launch_reduce_bf16_tp2(void* d_buf, const void* h_peer_nic, size_t elems, uint32_t rank, cudaStream_t stream);
void be_roce_launch_reduce_f32_tp2(float* d_buf, const float* h_peer_nic, size_t elems, uint32_t rank, cudaStream_t stream);
void be_roce_launch_pack_mxfp8(const void* src_bf16, uint8_t* dst_fp8_nic, uint8_t* dst_sc_nic, size_t elems, cudaStream_t stream);
void be_roce_launch_reduce_mxfp8_tp2(const void* local_bf16, const uint8_t* peer_fp8_nic, const uint8_t* peer_sc_nic, void* out_bf16, size_t elems, uint32_t rank, cudaStream_t stream);
}

#if defined(BE_HAS_IBVERBS)

namespace {

constexpr int kMaxRails = 4;
constexpr int kSlots    = 2;

struct NicInfo {
    char     dev_name[64];
    uint32_t ipv4;
    uint32_t net24;
};

struct QpWire {
    uint32_t qpn;
    uint32_t psn;
    uint16_t lid;
    uint16_t mtu_code;
    uint8_t  gid[16];
    uint32_t rkey_recv[kSlots];
    uint64_t raddr_recv[kSlots];
};

static bool tcp_send_all(int fd, const void* buf, size_t len) {
    const uint8_t* p = static_cast<const uint8_t*>(buf);
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = send(fd, p + sent, len - sent, MSG_NOSIGNAL);
        if (n <= 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

static bool tcp_recv_all(int fd, void* buf, size_t len) {
    uint8_t* p = static_cast<uint8_t*>(buf);
    size_t got = 0;
    while (got < len) {
        ssize_t n = recv(fd, p + got, len - got, 0);
        if (n <= 0) return false;
        got += static_cast<size_t>(n);
    }
    return true;
}

static int tcp_bootstrap_connect(uint32_t rank, const char* peer_host, uint32_t port) {
    if (rank == 0) {
        int srv = socket(AF_INET, SOCK_STREAM, 0);
        if (srv < 0) return -1;
        int one = 1;
        setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        struct sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_addr.s_addr = INADDR_ANY;
        addr.sin_port = htons(static_cast<uint16_t>(port));
        if (bind(srv, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0 || listen(srv, 4) != 0) {
            close(srv);
            return -1;
        }
        int cli = accept(srv, nullptr, nullptr);
        close(srv);
        if (cli >= 0) setsockopt(cli, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
        return cli;
    } else {
        if (!peer_host || !peer_host[0]) return -1;
        struct addrinfo hints{}, *res = nullptr;
        hints.ai_family = AF_INET;
        hints.ai_socktype = SOCK_STREAM;
        char pbuf[16];
        snprintf(pbuf, sizeof(pbuf), "%u", port);
        if (getaddrinfo(peer_host, pbuf, &hints, &res) != 0 || !res) return -1;

        int cli = -1;
        for (int attempt = 0; attempt < 200; ++attempt) {
            cli = socket(res->ai_family, res->ai_socktype, res->ai_protocol);
            if (cli >= 0 && connect(cli, res->ai_addr, res->ai_addrlen) == 0) {
                int one = 1;
                setsockopt(cli, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
                break;
            }
            if (cli >= 0) { close(cli); cli = -1; }
            usleep(50000);
        }
        freeaddrinfo(res);
        return cli;
    }
}

static std::string netdev_for_ib(const char* dev) {
    char path[256];
    snprintf(path, sizeof(path), "/sys/class/infiniband/%s/device/net", dev);
    DIR* d = opendir(path);
    if (!d) return "";
    std::string res;
    while (struct dirent* e = readdir(d)) {
        if (e->d_name[0] != '.') { res = e->d_name; break; }
    }
    closedir(d);
    return res;
}

static uint32_t ipv4_for_netdev(const std::string& ndev) {
    if (ndev.empty()) return 0;
    struct ifaddrs* ifa = nullptr;
    if (getifaddrs(&ifa) != 0 || !ifa) return 0;
    uint32_t ip = 0;
    for (struct ifaddrs* cur = ifa; cur; cur = cur->ifa_next) {
        if (cur->ifa_addr && cur->ifa_addr->sa_family == AF_INET && ndev == cur->ifa_name) {
            ip = ntohl(reinterpret_cast<struct sockaddr_in*>(cur->ifa_addr)->sin_addr.s_addr);
            break;
        }
    }
    freeifaddrs(ifa);
    return ip;
}

static std::vector<NicInfo> enumerate_active_nics() {
    std::vector<NicInfo> out;
    int n = 0;
    struct ibv_device** list = ibv_get_device_list(&n);
    if (!list) return out;
    for (int i = 0; i < n; ++i) {
        const char* name = ibv_get_device_name(list[i]);
        struct ibv_context* ctx = ibv_open_device(list[i]);
        if (!ctx) continue;
        struct ibv_port_attr pattr{};
        if (ibv_query_port(ctx, 1, &pattr) == 0 && pattr.state == IBV_PORT_ACTIVE) {
            std::string nd = netdev_for_ib(name);
            uint32_t ip = ipv4_for_netdev(nd);
            NicInfo info{};
            snprintf(info.dev_name, sizeof(info.dev_name), "%s", name);
            info.ipv4 = ip;
            info.net24 = ip & 0xFFFFFF00u;
            out.push_back(info);
        }
        ibv_close_device(ctx);
    }
    ibv_free_device_list(list);
    std::sort(out.begin(), out.end(), [](const NicInfo& a, const NicInfo& b) {
        if (a.net24 != b.net24) return a.net24 < b.net24;
        return strcmp(a.dev_name, b.dev_name) < 0;
    });
    return out;
}

static int select_rocev2_gid(struct ibv_context* ctx, int port) {
    struct ibv_port_attr pattr{};
    if (ibv_query_port(ctx, port, &pattr) != 0) return 0;
    int fallback = 0;
    for (int i = 0; i < pattr.gid_tbl_len && i < 64; ++i) {
        union ibv_gid gid{};
        if (ibv_query_gid(ctx, port, i, &gid) != 0) continue;
        bool zero = true;
        for (int b = 0; b < 16; ++b) if (gid.raw[b] != 0) { zero = false; break; }
        if (zero) continue;
        char path[256];
        snprintf(path, sizeof(path), "/sys/class/infiniband/%s/ports/%d/gid_attrs/types/%d",
                 ibv_get_device_name(ctx->device), port, i);
        bool is_v2 = false;
        if (FILE* f = fopen(path, "r")) {
            char line[64]{};
            if (fgets(line, sizeof(line), f)) is_v2 = (strstr(line, "v2") != nullptr);
            fclose(f);
        }
        bool is_v4 = true;
        for (int b = 0; b < 10; ++b) if (gid.raw[b] != 0) is_v4 = false;
        if (gid.raw[10] != 0xFF || gid.raw[11] != 0xFF) is_v4 = false;
        if (is_v2 && is_v4) return i;
        if (is_v2) fallback = i;
    }
    return fallback;
}

static uint32_t mtu_code_to_bytes(uint16_t code) {
    switch (static_cast<enum ibv_mtu>(code)) {
        case IBV_MTU_256:  return 256;
        case IBV_MTU_512:  return 512;
        case IBV_MTU_1024: return 1024;
        case IBV_MTU_2048: return 2048;
        case IBV_MTU_4096: return 4096;
        default:           return 1024;
    }
}

struct Rail {
    std::string         dev_name;
    struct ibv_context* ctx = nullptr;
    struct ibv_pd*      pd  = nullptr;
    struct ibv_td*      td  = nullptr;
    struct ibv_pd*      parent_pd = nullptr;
    struct ibv_cq*      cq  = nullptr;
    struct ibv_qp*      qp  = nullptr;
    struct ibv_mr*      mr_send[kSlots]{};
    struct ibv_mr*      mr_recv[kSlots]{};
    QpWire              local{};
    QpWire              remote{};
    int                 gid_idx = 0;
    uint32_t            max_inline = 256;
    uint32_t            negotiated_mtu = 1024;
    int                 pending_send = 0;
    int                 avail_recv = 0;
    int                 posted_recvs = 0;

    bool init_local(const std::string& name, void* h_send[kSlots], void* h_recv[kSlots],
                    size_t buf_bytes, uint32_t rank, uint32_t rail_idx)
    {
        dev_name = name;
        int n = 0;
        struct ibv_device** list = ibv_get_device_list(&n);
        if (!list) return false;
        struct ibv_device* found = nullptr;
        for (int i = 0; i < n; ++i) {
            if (name == ibv_get_device_name(list[i])) { found = list[i]; break; }
        }
        if (!found) { ibv_free_device_list(list); return false; }
        ctx = ibv_open_device(found);
        ibv_free_device_list(list);
        if (!ctx) return false;

        struct ibv_port_attr pattr{};
        if (ibv_query_port(ctx, 1, &pattr) != 0 || pattr.state != IBV_PORT_ACTIVE) return false;
        pd = ibv_alloc_pd(ctx);
        cq = ibv_create_cq(ctx, 256, nullptr, nullptr, 0);
        if (!pd || !cq) return false;

        struct ibv_td_init_attr td_attr{};
        td = ibv_alloc_td(ctx, &td_attr);
        if (td) {
            struct ibv_parent_domain_init_attr pda{};
            pda.pd = pd; pda.td = td;
            parent_pd = ibv_alloc_parent_domain(ctx, &pda);
        }
        struct ibv_pd* qp_pd = parent_pd ? parent_pd : pd;
        for (uint32_t inl : {512u, 256u}) {
            struct ibv_qp_init_attr_ex qex{};
            qex.send_cq = cq; qex.recv_cq = cq; qex.qp_type = IBV_QPT_RC;
            qex.cap.max_send_wr = 128; qex.cap.max_recv_wr = 128;
            qex.cap.max_send_sge = 1;  qex.cap.max_recv_sge = 1;
            qex.cap.max_inline_data = inl;
            qex.comp_mask = IBV_QP_INIT_ATTR_PD;
            qex.pd = qp_pd;
            qp = ibv_create_qp_ex(ctx, &qex);
            if (qp) { max_inline = std::min(inl, qex.cap.max_inline_data); break; }
        }
        if (!qp) {
            struct ibv_qp_init_attr qinit{};
            qinit.send_cq = cq; qinit.recv_cq = cq; qinit.qp_type = IBV_QPT_RC;
            qinit.cap.max_send_wr = 128; qinit.cap.max_recv_wr = 128;
            qinit.cap.max_send_sge = 1;  qinit.cap.max_recv_sge = 1;
            qinit.cap.max_inline_data = 256;
            qp = ibv_create_qp(pd, &qinit);
            max_inline = std::min(256u, qinit.cap.max_inline_data);
        }
        if (!qp) return false;

        int acc = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ;
        for (int s = 0; s < kSlots; ++s) {
            mr_send[s] = ibv_reg_mr(pd, h_send[s], buf_bytes, acc);
            mr_recv[s] = ibv_reg_mr(pd, h_recv[s], buf_bytes, acc);
            if (!mr_send[s] || !mr_recv[s]) return false;
        }
        gid_idx = select_rocev2_gid(ctx, 1);
        union ibv_gid gid{};
        if (ibv_query_gid(ctx, 1, gid_idx, &gid) != 0) return false;

        struct ibv_qp_attr attr{};
        attr.qp_state = IBV_QPS_INIT;
        attr.pkey_index = 0;
        attr.port_num = 1;
        attr.qp_access_flags = acc;
        if (ibv_modify_qp(qp, &attr, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS) != 0) return false;

        local.qpn = qp->qp_num;
        local.psn = (0x202600u + rank * 37u + rail_idx * 13u) & 0xFFFFFFu;
        local.lid = pattr.lid;
        local.mtu_code = static_cast<uint16_t>(pattr.active_mtu);
        memcpy(local.gid, gid.raw, 16);
        for (int s = 0; s < kSlots; ++s) {
            local.rkey_recv[s]  = mr_recv[s]->rkey;
            local.raddr_recv[s] = reinterpret_cast<uint64_t>(h_recv[s]);
        }
        return true;
    }

    bool post_recvs(int count) {
        struct ibv_recv_wr wrs[32];
        struct ibv_recv_wr* bad = nullptr;
        int n = std::min(count, 32);
        for (int i = 0; i < n; ++i) {
            memset(&wrs[i], 0, sizeof(wrs[i]));
            wrs[i].wr_id = 0x2000ULL;
            wrs[i].next = (i + 1 < n) ? &wrs[i + 1] : nullptr;
        }
        if (ibv_post_recv(qp, wrs, &bad) != 0) return false;
        posted_recvs += n;
        return true;
    }

    bool connect_remote(const QpWire& rem) {
        remote = rem;
        if (!post_recvs(32) || !post_recvs(32)) return false;

        struct ibv_qp_attr attr{};
        attr.qp_state = IBV_QPS_RTR;
        uint16_t neg = std::min(local.mtu_code, rem.mtu_code);
        negotiated_mtu = mtu_code_to_bytes(neg);
        attr.path_mtu = static_cast<enum ibv_mtu>(neg);
        attr.dest_qp_num = rem.qpn;
        attr.rq_psn = rem.psn;
        attr.max_dest_rd_atomic = 1;
        attr.min_rnr_timer = 12;
        attr.ah_attr.is_global = 1;
        attr.ah_attr.port_num = 1;
        attr.ah_attr.grh.sgid_index = static_cast<uint8_t>(gid_idx);
        attr.ah_attr.grh.hop_limit = 64;
        memcpy(attr.ah_attr.grh.dgid.raw, rem.gid, 16);
        int rtr_mask = IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU |
                       IBV_QP_DEST_QPN | IBV_QP_RQ_PSN |
                       IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER;
        if (ibv_modify_qp(qp, &attr, rtr_mask) != 0) return false;

        memset(&attr, 0, sizeof(attr));
        attr.qp_state = IBV_QPS_RTS;
        attr.timeout = 18;
        attr.retry_cnt = 7;
        attr.rnr_retry = 7;
        attr.sq_psn = local.psn;
        attr.max_rd_atomic = 1;
        int rts_mask = IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT |
                       IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC;
        return ibv_modify_qp(qp, &attr, rts_mask) == 0;
    }

    bool poll_once() {
        struct ibv_wc wc[16];
        int n = ibv_poll_cq(cq, 16, wc);
        if (n < 0) return false;
        for (int i = 0; i < n; ++i) {
            if (wc[i].status != IBV_WC_SUCCESS) return false;
            if (wc[i].wr_id == 0x1000ULL) { if (pending_send > 0) --pending_send; }
            else if (wc[i].wr_id == 0x2000ULL) { ++avail_recv; --posted_recvs; }
        }
        return true;
    }

    bool post_write_imm(int slot, size_t off, size_t len, uint32_t imm) {
        while (pending_send >= 8) { if (!poll_once()) return false; }
        struct ibv_sge sge{};
        sge.addr   = reinterpret_cast<uint64_t>(mr_send[slot]->addr) + off;
        sge.length = static_cast<uint32_t>(len);
        sge.lkey   = mr_send[slot]->lkey;
        struct ibv_send_wr wr{}, *bad = nullptr;
        wr.wr_id = 0x1000ULL;
        wr.sg_list = &sge;
        wr.num_sge = 1;
        wr.opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
        wr.send_flags = IBV_SEND_SIGNALED;
        if (len <= max_inline) wr.send_flags |= IBV_SEND_INLINE;
        wr.imm_data = htonl(imm);
        wr.wr.rdma.remote_addr = remote.raddr_recv[slot] + off;
        wr.wr.rdma.rkey        = remote.rkey_recv[slot];
        if (ibv_post_send(qp, &wr, &bad) != 0) return false;
        ++pending_send;
        return true;
    }

    bool wait_recv_one() {
        auto t0 = std::chrono::steady_clock::now();
        uint64_t spins = 0;
        while (avail_recv == 0) {
            if (!poll_once()) return false;
            if ((++spins & 65535ULL) == 0ULL) {
                if (std::chrono::duration_cast<std::chrono::seconds>(
                        std::chrono::steady_clock::now() - t0).count() >= 30) {
                    return false;
                }
            }
        }
        --avail_recv;
        if (posted_recvs < 32) { if (!post_recvs(32)) return false; }
        return true;
    }

    bool drain_sends() {
        while (pending_send > 0) { if (!poll_once()) return false; }
        return true;
    }

    void destroy() {
        if (qp) ibv_destroy_qp(qp);
        for (int s = 0; s < kSlots; ++s) {
            if (mr_send[s]) ibv_dereg_mr(mr_send[s]);
            if (mr_recv[s]) ibv_dereg_mr(mr_recv[s]);
        }
        if (cq) ibv_destroy_cq(cq);
        if (parent_pd) ibv_dealloc_pd(parent_pd);
        if (td) ibv_dealloc_td(td);
        if (pd) ibv_dealloc_pd(pd);
        if (ctx) ibv_close_device(ctx);
        qp = nullptr; cq = nullptr; parent_pd = nullptr; td = nullptr; pd = nullptr; ctx = nullptr;
    }
};

} // namespace

struct be_roce_comm {
    uint32_t rank = 0;
    uint32_t world_size = 1;
    uint32_t num_rails = 0;
    size_t   buf_bytes = 0;
    int      slot = 0;
    uint32_t seq = 1;
    void*    h_send[kSlots]{};
    void*    h_recv[kSlots]{};
    void*    d_send[kSlots]{};
    void*    d_recv[kSlots]{};
    cudaEvent_t ev{};
    Rail     rails[kMaxRails];

    bool exchange_bytes(int s, size_t nbytes) {
        if (world_size <= 1 || num_rails == 0) return true;
        uint32_t imm = ++seq;
        if (num_rails == 1 || nbytes < 4096) {
            if (!rails[0].post_write_imm(s, 0, nbytes, imm)) return false;
            if (!rails[0].wait_recv_one()) return false;
            return rails[0].drain_sends();
        }
        /* Stripe across all paired 200GbE ConnectX-7 rails simultaneously! */
        size_t chunk = ((nbytes / num_rails) + 63ULL) & ~63ULL;
        uint32_t used = 0;
        for (uint32_t r = 0; r < num_rails; ++r) {
            size_t off = r * chunk;
            if (off >= nbytes) break;
            size_t len = std::min(chunk, nbytes - off);
            if (!rails[r].post_write_imm(s, off, len, imm)) return false;
            ++used;
        }
        for (uint32_t r = 0; r < used; ++r) {
            if (!rails[r].wait_recv_one()) return false;
        }
        for (uint32_t r = 0; r < used; ++r) {
            if (!rails[r].drain_sends()) return false;
        }
        return true;
    }
};

extern "C" int32_t be_roce_init(const be_roce_config_t *cfg, be_roce_comm_t **out_comm) {
    if (!cfg || !out_comm) return BE_ERR_INVALID_ARG;
    *out_comm = nullptr;
    auto *c = new be_roce_comm();
    c->rank = cfg->rank;
    c->world_size = cfg->world_size ? cfg->world_size : 1u;
    c->buf_bytes = cfg->max_msg_bytes ? cfg->max_msg_bytes : (16ULL << 20);
    if (c->world_size == 1) {
        *out_comm = c;
        return BE_OK;
    }
    if (c->world_size != 2 || c->rank >= 2) {
        delete c;
        return BE_ERR_INVALID_ARG;
    }

    for (int s = 0; s < kSlots; ++s) {
        if (cudaHostAlloc(&c->h_send[s], c->buf_bytes, cudaHostAllocMapped) != cudaSuccess ||
            cudaHostAlloc(&c->h_recv[s], c->buf_bytes, cudaHostAllocMapped) != cudaSuccess) {
            be_roce_close(c);
            return BE_ERR_ALLOC_FAILED;
        }
        cudaHostGetDevicePointer(&c->d_send[s], c->h_send[s], 0);
        cudaHostGetDevicePointer(&c->d_recv[s], c->h_recv[s], 0);
    }
    cudaEventCreateWithFlags(&c->ev, cudaEventDisableTiming);

    uint32_t port = cfg->bootstrap_port ? cfg->bootstrap_port : 29500u;
    int sock = tcp_bootstrap_connect(c->rank, cfg->peer_host, port);
    if (sock < 0) { be_roce_close(c); return BE_ERR_COMM_FAILED; }

    /* Exchange active NIC list and auto-pair every matching /24 ConnectX-7 direct subnet! */
    std::vector<NicInfo> loc_nics = enumerate_active_nics();
    uint32_t loc_cnt = static_cast<uint32_t>(loc_nics.size());
    uint32_t rem_cnt = 0;
    if (c->rank == 0) {
        if (!tcp_send_all(sock, &loc_cnt, 4) || (loc_cnt && !tcp_send_all(sock, loc_nics.data(), loc_cnt * sizeof(NicInfo))) ||
            !tcp_recv_all(sock, &rem_cnt, 4)) { close(sock); be_roce_close(c); return BE_ERR_COMM_FAILED; }
    } else {
        if (!tcp_recv_all(sock, &rem_cnt, 4)) { close(sock); be_roce_close(c); return BE_ERR_COMM_FAILED; }
    }
    std::vector<NicInfo> rem_nics(rem_cnt);
    if (c->rank == 0) {
        if (rem_cnt && !tcp_recv_all(sock, rem_nics.data(), rem_cnt * sizeof(NicInfo))) {
            close(sock); be_roce_close(c); return BE_ERR_COMM_FAILED;
        }
    } else {
        if (rem_cnt && !tcp_recv_all(sock, rem_nics.data(), rem_cnt * sizeof(NicInfo))) {
            close(sock); be_roce_close(c); return BE_ERR_COMM_FAILED;
        }
        if (!tcp_send_all(sock, &loc_cnt, 4) || (loc_cnt && !tcp_send_all(sock, loc_nics.data(), loc_cnt * sizeof(NicInfo)))) {
            close(sock); be_roce_close(c); return BE_ERR_COMM_FAILED;
        }
    }

    std::vector<std::string> paired_local;
    for (const auto& ln : loc_nics) {
        if (ln.net24 == 0) continue;
        for (const auto& rn : rem_nics) {
            if (rn.net24 == ln.net24 && rn.ipv4 != ln.ipv4) {
                paired_local.push_back(ln.dev_name);
                break;
            }
        }
    }
    if (paired_local.empty()) {
        close(sock); be_roce_close(c); return BE_ERR_COMM_FAILED;
    }
    if (paired_local.size() > static_cast<size_t>(kMaxRails)) paired_local.resize(kMaxRails);

    c->num_rails = static_cast<uint32_t>(paired_local.size());
    QpWire loc_wires[kMaxRails]{}, rem_wires[kMaxRails]{};
    for (uint32_t r = 0; r < c->num_rails; ++r) {
        if (!c->rails[r].init_local(paired_local[r], c->h_send, c->h_recv, c->buf_bytes, c->rank, r)) {
            close(sock); be_roce_close(c); return BE_ERR_COMM_FAILED;
        }
        loc_wires[r] = c->rails[r].local;
    }

    bool xok = false;
    if (c->rank == 0) {
        xok = tcp_send_all(sock, loc_wires, c->num_rails * sizeof(QpWire)) &&
              tcp_recv_all(sock, rem_wires, c->num_rails * sizeof(QpWire));
    } else {
        xok = tcp_recv_all(sock, rem_wires, c->num_rails * sizeof(QpWire)) &&
              tcp_send_all(sock, loc_wires, c->num_rails * sizeof(QpWire));
    }
    if (!xok) { close(sock); be_roce_close(c); return BE_ERR_COMM_FAILED; }

    for (uint32_t r = 0; r < c->num_rails; ++r) {
        if (!c->rails[r].connect_remote(rem_wires[r])) {
            close(sock); be_roce_close(c); return BE_ERR_COMM_FAILED;
        }
    }

    /* Final TCP barrier so both peers are RTS before first RDMA write! */
    uint32_t ready = 0xBEEF2026u, peer_ready = 0;
    if (c->rank == 0) {
        xok = tcp_send_all(sock, &ready, 4) && tcp_recv_all(sock, &peer_ready, 4);
    } else {
        xok = tcp_recv_all(sock, &peer_ready, 4) && tcp_send_all(sock, &ready, 4);
    }
    close(sock);
    if (!xok || peer_ready != ready) { be_roce_close(c); return BE_ERR_COMM_FAILED; }

    *out_comm = c;
    return BE_OK;
}

extern "C" void be_roce_close(be_roce_comm_t *c) {
    if (!c) return;
    for (uint32_t r = 0; r < kMaxRails; ++r) c->rails[r].destroy();
    if (c->ev) cudaEventDestroy(c->ev);
    for (int s = 0; s < kSlots; ++s) {
        if (c->h_send[s]) cudaFreeHost(c->h_send[s]);
        if (c->h_recv[s]) cudaFreeHost(c->h_recv[s]);
    }
    delete c;
}

extern "C" int32_t be_roce_allreduce_bf16(be_roce_comm_t *c, void *d_buf, size_t elems, void *cuda_stream) {
    if (!c) return BE_ERR_INVALID_ARG;
    if (c->world_size <= 1 || elems == 0) return BE_OK;
    const size_t nbytes = elems * sizeof(uint16_t);
    if (nbytes > c->buf_bytes) return BE_ERR_INVALID_ARG;
    cudaStream_t st = static_cast<cudaStream_t>(cuda_stream);
    const int s = c->slot;
    c->slot ^= 1;

    be_roce_launch_stage_to_nic(c->d_send[s], d_buf, nbytes, st);
    cudaEventRecord(c->ev, st);
    cudaEventSynchronize(c->ev);

    if (!c->exchange_bytes(s, nbytes)) return BE_ERR_COMM_FAILED;

    be_roce_launch_reduce_bf16_tp2(d_buf, c->d_recv[s], elems, c->rank, st);
    return BE_OK;
}

extern "C" int32_t be_roce_allreduce_f32(be_roce_comm_t *c, float *d_buf, size_t elems, void *cuda_stream) {
    if (!c) return BE_ERR_INVALID_ARG;
    if (c->world_size <= 1 || elems == 0) return BE_OK;
    const size_t nbytes = elems * sizeof(float);
    if (nbytes > c->buf_bytes) return BE_ERR_INVALID_ARG;
    cudaStream_t st = static_cast<cudaStream_t>(cuda_stream);
    const int s = c->slot;
    c->slot ^= 1;

    be_roce_launch_stage_to_nic(c->d_send[s], d_buf, nbytes, st);
    cudaEventRecord(c->ev, st);
    cudaEventSynchronize(c->ev);

    if (!c->exchange_bytes(s, nbytes)) return BE_ERR_COMM_FAILED;

    be_roce_launch_reduce_f32_tp2(d_buf, static_cast<const float*>(c->d_recv[s]), elems, c->rank, st);
    return BE_OK;
}

extern "C" int32_t be_roce_reduce_scatter_mxfp8(
    be_roce_comm_t *c, const void *d_in_bf16, void *d_out_bf16, size_t total_elems, void *cuda_stream)
{
    if (!c || (total_elems % 64u) != 0) return BE_ERR_INVALID_ARG;
    if (c->world_size <= 1) {
        cudaMemcpyAsync(d_out_bf16, d_in_bf16, total_elems * 2, cudaMemcpyDeviceToDevice, static_cast<cudaStream_t>(cuda_stream));
        return BE_OK;
    }
    const size_t half = total_elems / 2;
    const size_t groups = half / 32;
    const size_t wire_bytes = ((half + groups + 63ULL) & ~63ULL);
    if (wire_bytes > c->buf_bytes) return BE_ERR_INVALID_ARG;
    cudaStream_t st = static_cast<cudaStream_t>(cuda_stream);
    const int s = c->slot;
    c->slot ^= 1;

    /* Send peer's half quantized to OCP MXFP8 (~2x wire compression!), keep local half in BF16 */
    const size_t send_off = (c->rank == 0u) ? half : 0u;
    const size_t keep_off = (c->rank == 0u) ? 0u : half;
    const uint16_t* in_u16 = static_cast<const uint16_t*>(d_in_bf16);

    uint8_t* send_fp8 = static_cast<uint8_t*>(c->d_send[s]);
    uint8_t* send_sc  = send_fp8 + half;
    be_roce_launch_pack_mxfp8(in_u16 + send_off, send_fp8, send_sc, half, st);
    cudaEventRecord(c->ev, st);
    cudaEventSynchronize(c->ev);

    if (!c->exchange_bytes(s, wire_bytes)) return BE_ERR_COMM_FAILED;

    const uint8_t* recv_fp8 = static_cast<const uint8_t*>(c->d_recv[s]);
    const uint8_t* recv_sc  = recv_fp8 + half;
    be_roce_launch_reduce_mxfp8_tp2(in_u16 + keep_off, recv_fp8, recv_sc, d_out_bf16, half, c->rank, st);
    return BE_OK;
}

extern "C" int32_t be_roce_allgather_fp8(
    be_roce_comm_t *c, const void *d_in_local, void *d_out_full, size_t local_bytes, void *cuda_stream)
{
    if (!c || local_bytes > c->buf_bytes) return BE_ERR_INVALID_ARG;
    cudaStream_t st = static_cast<cudaStream_t>(cuda_stream);
    if (c->world_size <= 1) {
        cudaMemcpyAsync(d_out_full, d_in_local, local_bytes, cudaMemcpyDeviceToDevice, st);
        return BE_OK;
    }
    const int s = c->slot;
    c->slot ^= 1;

    be_roce_launch_stage_to_nic(c->d_send[s], d_in_local, local_bytes, st);
    cudaEventRecord(c->ev, st);
    cudaEventSynchronize(c->ev);

    if (!c->exchange_bytes(s, local_bytes)) return BE_ERR_COMM_FAILED;

    uint8_t* out_u8 = static_cast<uint8_t*>(d_out_full);
    size_t my_off   = c->rank * local_bytes;
    size_t peer_off = (1u - c->rank) * local_bytes;
    cudaMemcpyAsync(out_u8 + my_off, d_in_local, local_bytes, cudaMemcpyDeviceToDevice, st);
    be_roce_launch_copy_from_nic(out_u8 + peer_off, c->d_recv[s], local_bytes, st);
    return BE_OK;
}

extern "C" int32_t be_roce_bcast_ctrl_64b(be_roce_comm_t *c, void *msg_64b) {
    if (!c || !msg_64b) return BE_ERR_INVALID_ARG;
    if (c->world_size <= 1) return BE_OK;
    const int s = c->slot;
    c->slot ^= 1;
    memcpy(c->h_send[s], msg_64b, 64);
    if (!c->exchange_bytes(s, 64)) return BE_ERR_COMM_FAILED;
    if (c->rank != 0u) memcpy(msg_64b, c->h_recv[s], 64);
    return BE_OK;
}

extern "C" int32_t be_roce_selftest_tp2(const be_roce_config_t *cfg, be_roce_stats_t *out_stats) {
    if (!cfg || !out_stats) return BE_ERR_INVALID_ARG;
    memset(out_stats, 0, sizeof(*out_stats));
    be_roce_comm_t *c = nullptr;
    int32_t rc = be_roce_init(cfg, &c);
    if (rc != BE_OK) return rc;

    out_stats->active_rails = c->num_rails;
    out_stats->negotiated_mtu = c->num_rails ? c->rails[0].negotiated_mtu : 0u;
    out_stats->max_inline_bytes = c->num_rails ? c->rails[0].max_inline : 0u;

    cudaStream_t st = nullptr;
    cudaStreamCreate(&st);

    /* 1. Bit-exact 0-ULP BF16 AllReduce parity test (8192 elems = 16 KiB) */
    const size_t small_n = 8192;
    std::vector<__nv_bfloat16> h_loc(small_n), h_ref(small_n), h_out(small_n);
    for (size_t i = 0; i < small_n; ++i) {
        __nv_bfloat16 v0 = __float2bfloat16_rn(sinf((float)i * 0.17f) * 3.1f);
        __nv_bfloat16 v1 = __float2bfloat16_rn(cosf((float)i * 0.11f) * 2.7f);
        h_loc[i] = (c->rank == 0u) ? v0 : v1;
        h_ref[i] = __float2bfloat16_rn(__bfloat162float(v0) + __bfloat162float(v1));
    }
    __nv_bfloat16 *d_small = nullptr;
    cudaMalloc(&d_small, small_n * 2);
    cudaMemcpy(d_small, h_loc.data(), small_n * 2, cudaMemcpyHostToDevice);
    rc = be_roce_allreduce_bf16(c, d_small, small_n, st);
    cudaStreamSynchronize(st);
    cudaMemcpy(h_out.data(), d_small, small_n * 2, cudaMemcpyDeviceToHost);

    double max_err = 0.0;
    for (size_t i = 0; i < small_n; ++i) {
        uint16_t a, b;
        memcpy(&a, &h_out[i], 2);
        memcpy(&b, &h_ref[i], 2);
        if (a != b) {
            double e = fabs((double)__bfloat162float(h_out[i]) - (double)__bfloat162float(h_ref[i]));
            if (e > max_err) max_err = e;
            if (max_err == 0.0) max_err = 1.0e-9;
        }
    }
    out_stats->max_ulp_err = max_err;

    /* 2. Small message latency probe (16 KiB BF16 AllReduce, 20 iters, post-warmup median) */
    std::vector<double> small_us;
    for (int it = 0; it < 20; ++it) {
        auto t0 = std::chrono::steady_clock::now();
        be_roce_allreduce_bf16(c, d_small, small_n, st);
        cudaStreamSynchronize(st);
        auto t1 = std::chrono::steady_clock::now();
        if (it >= 4) small_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
    }
    std::sort(small_us.begin(), small_us.end());
    out_stats->small_ar_us = small_us[small_us.size() / 2];
    cudaFree(d_small);

    /* 3. Large message dual-rail bandwidth probe (8 MiB BF16 AllReduce + MXFP8 Reduce-Scatter) */
    const size_t large_n = 4ULL << 20; /* 4M BF16 = 8 MiB */
    __nv_bfloat16 *d_large = nullptr, *d_rs_out = nullptr;
    cudaMalloc(&d_large, large_n * 2);
    cudaMalloc(&d_rs_out, large_n);
    cudaMemset(d_large, 0x3C, large_n * 2);

    std::vector<double> large_s, mxfp8_s;
    for (int it = 0; it < 10; ++it) {
        auto t0 = std::chrono::steady_clock::now();
        be_roce_allreduce_bf16(c, d_large, large_n, st);
        cudaStreamSynchronize(st);
        auto t1 = std::chrono::steady_clock::now();
        if (it >= 2) large_s.push_back(std::chrono::duration<double>(t1 - t0).count());
    }
    std::sort(large_s.begin(), large_s.end());
    double med_large = large_s[large_s.size() / 2];
    /* Full-duplex bidirectional bytes transferred across link = 2 * 8 MiB = 16 MiB */
    out_stats->large_ar_gbps = ((2.0 * static_cast<double>(large_n * 2)) / 1e9) / med_large;

    for (int it = 0; it < 10; ++it) {
        auto t0 = std::chrono::steady_clock::now();
        be_roce_reduce_scatter_mxfp8(c, d_large, d_rs_out, large_n, st);
        cudaStreamSynchronize(st);
        auto t1 = std::chrono::steady_clock::now();
        if (it >= 2) mxfp8_s.push_back(std::chrono::duration<double>(t1 - t0).count());
    }
    std::sort(mxfp8_s.begin(), mxfp8_s.end());
    double med_mx = mxfp8_s[mxfp8_s.size() / 2];
    /* Effective BF16-equivalent throughput of 8 MiB Reduce-Scatter */
    out_stats->mxfp8_rs_gbps = ((static_cast<double>(large_n * 2)) / 1e9) / med_mx;

    cudaFree(d_large);
    cudaFree(d_rs_out);
    cudaStreamDestroy(st);
    be_roce_close(c);
    return (rc == BE_OK && max_err == 0.0) ? BE_OK : BE_ERR_INTERNAL;
}

#else

extern "C" int32_t be_roce_init(const be_roce_config_t *cfg, be_roce_comm_t **out_comm) {
    (void)cfg; (void)out_comm; return BE_ERR_UNAVAILABLE;
}
extern "C" void be_roce_close(be_roce_comm_t *c) { (void)c; }
extern "C" int32_t be_roce_allreduce_bf16(be_roce_comm_t *c, void *d_buf, size_t elems, void *st) {
    (void)c; (void)d_buf; (void)elems; (void)st; return BE_ERR_UNAVAILABLE;
}
extern "C" int32_t be_roce_allreduce_f32(be_roce_comm_t *c, float *d_buf, size_t elems, void *st) {
    (void)c; (void)d_buf; (void)elems; (void)st; return BE_ERR_UNAVAILABLE;
}
extern "C" int32_t be_roce_reduce_scatter_mxfp8(be_roce_comm_t *c, const void *in, void *out, size_t n, void *st) {
    (void)c; (void)in; (void)out; (void)n; (void)st; return BE_ERR_UNAVAILABLE;
}
extern "C" int32_t be_roce_allgather_fp8(be_roce_comm_t *c, const void *in, void *out, size_t n, void *st) {
    (void)c; (void)in; (void)out; (void)n; (void)st; return BE_ERR_UNAVAILABLE;
}
extern "C" int32_t be_roce_bcast_ctrl_64b(be_roce_comm_t *c, void *msg) {
    (void)c; (void)msg; return BE_ERR_UNAVAILABLE;
}
extern "C" int32_t be_roce_selftest_tp2(const be_roce_config_t *cfg, be_roce_stats_t *out_stats) {
    (void)cfg; (void)out_stats; return BE_ERR_UNAVAILABLE;
}

#endif

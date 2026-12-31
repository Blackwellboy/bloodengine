/*
 * spark_bridge.c — Runtime-loaded CUDA Driver / libbloodengine_cuda_spark.so bridge for DGX Spark (GB10 sm_121a/f).
 *
 * Uses dlopen on Linux so the Blood workspace compiles and runs tests hermetically on macOS and
 * headless Linux build hosts without requiring libcuda.so at link time.
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#include <stdio.h>
#include <string.h>
#include "spark_bridge.h"

#if defined(__linux__)
#include "../../../native/cuda/spark/spark_engine.h"
#include "../../../native/cuda/spark/spark_roce.h"
#include <dlfcn.h>
#include <unistd.h>

typedef int CUresult;
typedef int CUdevice;
typedef CUresult (*fn_cuInit)(unsigned int);
typedef CUresult (*fn_cuDeviceGetCount)(int *);
typedef CUresult (*fn_cuDeviceGet)(CUdevice *, int);
typedef CUresult (*fn_cuDeviceGetName)(char *, int, CUdevice);
typedef CUresult (*fn_cuDeviceTotalMem_v2)(size_t *, CUdevice);
typedef CUresult (*fn_cuDeviceGetAttribute)(int *, int, CUdevice);

#define BE_CU_ATTR_MULTIPROCESSOR_COUNT 16
#define BE_CU_ATTR_CLOCK_RATE           13
#define BE_CU_ATTR_INTEGRATED           18
#define BE_CU_ATTR_COMPUTE_MAJOR        75
#define BE_CU_ATTR_COMPUTE_MINOR        76

typedef int32_t (*fn_be_cuda_rmsnorm)(
    const float *, size_t, const float *, size_t, float, float *, size_t, be_kernel_probe_t *);
typedef int32_t (*fn_be_cuda_verify_op)(uint32_t, be_kernel_probe_t *);
typedef int32_t (*fn_be_cuda_verify_quant)(uint32_t, uint32_t, uint32_t, be_kernel_probe_t *);
typedef int32_t (*fn_be_cuda_verify_dio)(const uint8_t *, size_t, uint64_t, be_kernel_probe_t *);
typedef int32_t (*fn_be_cuda_bench)(uint32_t, be_kernel_probe_t *);

/* Resolve the functions at runtime using the engine's public C types. */
typedef int32_t (*fn_be_roce_selftest_cluster)(
    const be_roce_config_t *, be_roce_stats_t *, be_roce_nic_info_t *, uint32_t, uint32_t *);
typedef int32_t (*fn_be_engine_load)(const be_engine_opts_t *, be_engine_t **, be_engine_info_t *);
typedef void    (*fn_be_engine_free)(be_engine_t *);
typedef int32_t (*fn_be_engine_generate)(
    be_engine_t *, const int32_t *, uint32_t, uint32_t, int32_t, uint32_t, const char *,
    int32_t *, uint32_t *, be_gen_stats_t *);

static void *g_spark_lib = NULL;

static void *load_spark_lib(void) {
    if (g_spark_lib) return g_spark_lib;
    const char *candidates[] = {
        "libbloodengine_cuda_spark.so",
        "./native/cuda/build/libbloodengine_cuda_spark.so",
        "../../native/cuda/build/libbloodengine_cuda_spark.so",
    };
    for (size_t i = 0; i < sizeof(candidates) / sizeof(candidates[0]); i++) {
        void *h = dlopen(candidates[i], RTLD_LAZY | RTLD_LOCAL);
        if (h) { g_spark_lib = h; return h; }
    }
    return NULL;
}

static uint64_t linux_host_ram_bytes(void) {
    long pages = sysconf(_SC_PHYS_PAGES);
    long psize = sysconf(_SC_PAGE_SIZE);
    if (pages <= 0 || psize <= 0) return 0;
    return (uint64_t)pages * (uint64_t)psize;
}

int32_t be_spark_probe(be_device_info_t *out_info) {
    if (!out_info) return BE_ERR_INVALID_ARG;
    memset(out_info, 0, sizeof(*out_info));
    out_info->abi_version = BLOODENGINE_ABI_VERSION;
    out_info->backend_kind = BE_BACKEND_CUDA_SPARK;

    void *lib = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!lib) return BE_ERR_UNAVAILABLE;

    fn_cuInit p_init = (fn_cuInit)dlsym(lib, "cuInit");
    fn_cuDeviceGetCount p_count = (fn_cuDeviceGetCount)dlsym(lib, "cuDeviceGetCount");
    fn_cuDeviceGet p_get = (fn_cuDeviceGet)dlsym(lib, "cuDeviceGet");
    fn_cuDeviceGetName p_name = (fn_cuDeviceGetName)dlsym(lib, "cuDeviceGetName");
    fn_cuDeviceTotalMem_v2 p_mem = (fn_cuDeviceTotalMem_v2)dlsym(lib, "cuDeviceTotalMem_v2");
    fn_cuDeviceGetAttribute p_attr = (fn_cuDeviceGetAttribute)dlsym(lib, "cuDeviceGetAttribute");

    if (!p_init || !p_count || !p_get || !p_name || !p_mem || !p_attr || p_init(0) != 0) {
        dlclose(lib);
        return BE_ERR_UNAVAILABLE;
    }
    int count = 0;
    if (p_count(&count) != 0 || count <= 0) { dlclose(lib); return BE_ERR_UNAVAILABLE; }
    CUdevice dev = 0;
    if (p_get(&dev, 0) != 0) { dlclose(lib); return BE_ERR_UNAVAILABLE; }

    int major = 0, minor = 0, sms = 0, integrated = 0, clk_khz = 0;
    size_t vram = 0;
    char dev_name[128];
    memset(dev_name, 0, sizeof(dev_name));
    p_name(dev_name, (int)sizeof(dev_name) - 1, dev);
    p_mem(&vram, dev);
    p_attr(&major, BE_CU_ATTR_COMPUTE_MAJOR, dev);
    p_attr(&minor, BE_CU_ATTR_COMPUTE_MINOR, dev);
    p_attr(&sms, BE_CU_ATTR_MULTIPROCESSOR_COUNT, dev);
    p_attr(&integrated, BE_CU_ATTR_INTEGRATED, dev);
    p_attr(&clk_khz, BE_CU_ATTR_CLOCK_RATE, dev);
    dlclose(lib);

    int is_spark = (major == 12 && minor == 1) || (major >= 12 && integrated && sms <= 64);
    out_info->available = is_spark ? 1u : 0u;
    out_info->device_count = (uint32_t)count;
    out_info->compute_major = (uint32_t)major;
    out_info->compute_minor = (uint32_t)minor;
    out_info->sm_or_core_count = (uint32_t)sms;
    out_info->unified_memory = integrated ? 1u : 0u;
    out_info->current_clock_mhz = (clk_khz > 0) ? (uint32_t)(clk_khz / 1000) : 0u;
    out_info->vram_bytes = (uint64_t)vram;
    out_info->host_ram_bytes = linux_host_ram_bytes();

    size_t nlen = strlen(dev_name);
    if (nlen > sizeof(out_info->name) - 1) nlen = sizeof(out_info->name) - 1;
    memcpy(out_info->name, dev_name, nlen);
    out_info->name_len = (uint32_t)nlen;

    char arch_buf[64];
    int alen = snprintf(arch_buf, sizeof(arch_buf), "sm_%d%da", major, minor);
    if (alen > 0) {
        if ((size_t)alen > sizeof(out_info->arch) - 1) alen = (int)sizeof(out_info->arch) - 1;
        memcpy(out_info->arch, arch_buf, (size_t)alen);
        out_info->arch_len = (uint32_t)alen;
    }

    uint64_t feats = BE_FEAT_CUDA_GRAPHS | BE_FEAT_IO_URING_DIRECT;
    if (integrated) feats |= BE_FEAT_UNIFIED_MEMORY;
    if (major >= 12) feats |= BE_FEAT_BLACKWELL_FP4 | BE_FEAT_BLACKWELL_MXFP8 | BE_FEAT_ROCEV2_RDMA;
    out_info->feature_flags = feats;
    return is_spark ? BE_OK : BE_ERR_UNAVAILABLE;
}

static int32_t set_unavail(be_kernel_probe_t *out_probe) {
    if (out_probe) {
        memset(out_probe, 0, sizeof(*out_probe));
        out_probe->status = BE_ERR_UNAVAILABLE;
    }
    return BE_ERR_UNAVAILABLE;
}

int32_t be_spark_rmsnorm_f32(
    const float *x, size_t x_len, const float *weight, size_t weight_len,
    float eps, float *out, size_t out_len, be_kernel_probe_t *out_probe)
{
    void *lib = load_spark_lib();
    if (!lib) return set_unavail(out_probe);
    fn_be_cuda_rmsnorm fn = (fn_be_cuda_rmsnorm)dlsym(lib, "be_cuda_spark_rmsnorm_f32");
    if (!fn) return set_unavail(out_probe);
    return fn(x, x_len, weight, weight_len, eps, out, out_len, out_probe);
}

int32_t be_spark_verify_op(uint32_t op_kind, be_kernel_probe_t *out_probe) {
    void *lib = load_spark_lib();
    if (!lib) return set_unavail(out_probe);
    fn_be_cuda_verify_op fn = (fn_be_cuda_verify_op)dlsym(lib, "be_cuda_spark_verify_op");
    if (!fn) return set_unavail(out_probe);
    return fn(op_kind, out_probe);
}

int32_t be_spark_verify_quant(uint32_t quant_kind, uint32_t rows, uint32_t cols, be_kernel_probe_t *out_probe) {
    void *lib = load_spark_lib();
    if (!lib) return set_unavail(out_probe);
    fn_be_cuda_verify_quant fn = (fn_be_cuda_verify_quant)dlsym(lib, "be_cuda_spark_verify_quant");
    if (!fn) return set_unavail(out_probe);
    return fn(quant_kind, rows, cols, out_probe);
}

int32_t be_spark_verify_dio_arena(
    const uint8_t *path, size_t path_len, uint64_t expected_fnv1a, be_kernel_probe_t *out_probe)
{
    void *lib = load_spark_lib();
    if (!lib) return set_unavail(out_probe);
    fn_be_cuda_verify_dio fn = (fn_be_cuda_verify_dio)dlsym(lib, "be_cuda_spark_verify_dio_arena");
    if (!fn) return set_unavail(out_probe);
    return fn(path, path_len, expected_fnv1a, out_probe);
}

int32_t be_spark_bench_roofline(uint32_t bench_kind, be_kernel_probe_t *out_probe) {
    void *lib = load_spark_lib();
    if (!lib) return set_unavail(out_probe);
    fn_be_cuda_bench fn = (fn_be_cuda_bench)dlsym(lib, "be_cuda_spark_bench_roofline");
    if (!fn) return set_unavail(out_probe);
    return fn(bench_kind, out_probe);
}

int32_t be_spark_roce_selftest(
    uint32_t rank,
    uint32_t world_size,
    const uint8_t *peer_host, size_t peer_host_len,
    uint32_t port,
    be_spark_roce_stats_t *out_stats)
{
    if (!out_stats) return BE_ERR_INVALID_ARG;
    memset(out_stats, 0, sizeof(*out_stats));
    if (world_size < 2u || world_size > 4u || rank >= world_size || peer_host_len >= 256u) {
        out_stats->status = BE_ERR_INVALID_ARG;
        return BE_ERR_INVALID_ARG;
    }
    void *lib = load_spark_lib();
    if (!lib) { out_stats->status = BE_ERR_UNAVAILABLE; return BE_ERR_UNAVAILABLE; }
    fn_be_roce_selftest_cluster fn = (fn_be_roce_selftest_cluster)dlsym(lib, "be_roce_selftest_cluster");
    if (!fn) { out_stats->status = BE_ERR_UNAVAILABLE; return BE_ERR_UNAVAILABLE; }

    char peer_c[256];
    memset(peer_c, 0, sizeof(peer_c));
    if (peer_host && peer_host_len > 0) {
        memcpy(peer_c, peer_host, peer_host_len);
        peer_c[peer_host_len] = '\0';
    }
    be_roce_config_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.rank = rank;
    cfg.world_size = world_size;
    cfg.mtu_bytes = 4096u;
    cfg.enable_inline_rdma = 1u;
    cfg.bootstrap_port = port ? port : 29520u;
    cfg.peer_host = peer_c[0] ? peer_c : NULL;
    cfg.max_msg_bytes = 32ULL << 20;

    be_roce_stats_t st;
    memset(&st, 0, sizeof(st));
    int32_t rc = fn(&cfg, &st, NULL, 0u, NULL);
    out_stats->status = rc;
    out_stats->active_rails = st.active_rails;
    out_stats->negotiated_mtu = st.negotiated_mtu;
    out_stats->max_inline_bytes = st.max_inline_bytes;
    out_stats->small_ar_us = st.small_ar_us;
    out_stats->large_ar_gbps = st.large_ar_gbps;
    out_stats->mxfp8_rs_gbps = st.mxfp8_rs_gbps;
    out_stats->max_ulp_err = st.max_ulp_err;
    return rc;
}

int32_t be_spark_run_infer_cluster(
    const uint8_t *model_path, size_t model_path_len,
    const int32_t *prompt_ids, size_t prompt_len,
    uint32_t max_new_tokens,
    uint32_t kv_mode,
    uint32_t weight_mode,
    uint32_t tp_rank,
    uint32_t tp_world_size,
    const uint8_t *peer_host, size_t peer_host_len,
    uint32_t roce_port,
    uint32_t enable_spec,
    int32_t *out_tokens, size_t out_cap,
    be_spark_infer_stats_t *out_stats)
{
    if (!out_stats) return BE_ERR_INVALID_ARG;
    memset(out_stats, 0, sizeof(*out_stats));
    if (!model_path || model_path_len == 0 || model_path_len >= 1024 ||
        !prompt_ids || prompt_len == 0 || peer_host_len >= 256u) {
        out_stats->status = BE_ERR_INVALID_ARG;
        return BE_ERR_INVALID_ARG;
    }
    void *lib = load_spark_lib();
    if (!lib) { out_stats->status = BE_ERR_UNAVAILABLE; return BE_ERR_UNAVAILABLE; }
    fn_be_engine_load p_load = (fn_be_engine_load)dlsym(lib, "be_engine_load");
    fn_be_engine_free p_free = (fn_be_engine_free)dlsym(lib, "be_engine_free");
    fn_be_engine_generate p_gen = (fn_be_engine_generate)dlsym(lib, "be_engine_generate");
    if (!p_load || !p_free || !p_gen) { out_stats->status = BE_ERR_UNAVAILABLE; return BE_ERR_UNAVAILABLE; }

    char path_c[1024];
    memcpy(path_c, model_path, model_path_len);
    path_c[model_path_len] = '\0';

    char peer_c[256];
    memset(peer_c, 0, sizeof(peer_c));
    if (peer_host && peer_host_len > 0) {
        memcpy(peer_c, peer_host, peer_host_len);
        peer_c[peer_host_len] = '\0';
    }

    be_engine_opts_t opts;
    memset(&opts, 0, sizeof(opts));
    opts.struct_size = (uint32_t)sizeof(opts);
    opts.abi_version = BE_SPARK_ENGINE_OPTS_ABI_VERSION;
    opts.model_path = path_c;
    opts.kv_mode = kv_mode;
    opts.weight_mode = weight_mode;
    opts.max_seq_len = (prompt_len + max_new_tokens + 64u > 2048u) ? (uint32_t)(prompt_len + max_new_tokens + 64u) : 2048u;
    opts.max_batch_size = 1;
    opts.use_cuda_graph = 1;
    opts.use_direct_io = 1;
    opts.tp_world_size = (tp_world_size >= 1u && tp_world_size <= 4u) ? tp_world_size : 1u;
    opts.tp_rank = (tp_rank < opts.tp_world_size) ? tp_rank : 0u;
    opts.roce_port = roce_port ? roce_port : 29520u;
    opts.roce_peer_host = peer_c[0] ? peer_c : NULL;

    be_engine_t *eng = NULL;
    be_engine_info_t info;
    memset(&info, 0, sizeof(info));
    int32_t rc = p_load(&opts, &eng, &info);
    if (rc != BE_OK || !eng) { out_stats->status = rc; return rc; }

    uint32_t req_gen = max_new_tokens;
    if ((size_t)req_gen > out_cap) req_gen = (uint32_t)out_cap;
    uint32_t got_len = 0;
    be_gen_stats_t gstats;
    memset(&gstats, 0, sizeof(gstats));
    rc = p_gen(eng, prompt_ids, (uint32_t)prompt_len, req_gen, BE_EOS_FROM_CONFIG,
               enable_spec, NULL, out_tokens, &got_len, &gstats);
    p_free(eng);

    out_stats->status = rc;
    out_stats->num_layers = info.num_layers;
    out_stats->hidden_size = info.hidden_size;
    out_stats->generated_tokens = got_len;
    out_stats->weight_bytes = info.weight_bytes;
    out_stats->kv_bytes = info.kv_bytes;
    out_stats->load_ms = info.load_ms;
    out_stats->ttft_ms = gstats.ttft_ms;
    out_stats->decode_tok_s = gstats.decode_tok_s;
    out_stats->page_cache_delta_mb = info.page_cache_delta_mb;
    return rc;
}

int32_t be_spark_run_infer(
    const uint8_t *model_path, size_t model_path_len,
    const int32_t *prompt_ids, size_t prompt_len,
    uint32_t max_new_tokens,
    uint32_t kv_mode,
    uint32_t weight_mode,
    int32_t *out_tokens, size_t out_cap,
    be_spark_infer_stats_t *out_stats)
{
    return be_spark_run_infer_cluster(
        model_path, model_path_len, prompt_ids, prompt_len, max_new_tokens,
        kv_mode, weight_mode, 0u, 1u, NULL, 0u, 29520u, 0u, out_tokens, out_cap, out_stats);
}

#else

static int32_t set_unavail(be_kernel_probe_t *out_probe) {
    if (out_probe) {
        memset(out_probe, 0, sizeof(*out_probe));
        out_probe->status = BE_ERR_UNAVAILABLE;
    }
    return BE_ERR_UNAVAILABLE;
}

int32_t be_spark_probe(be_device_info_t *out_info) {
    if (!out_info) return BE_ERR_INVALID_ARG;
    memset(out_info, 0, sizeof(*out_info));
    out_info->abi_version = BLOODENGINE_ABI_VERSION;
    out_info->backend_kind = BE_BACKEND_CUDA_SPARK;
    out_info->available = 0;
    return BE_ERR_UNAVAILABLE;
}

int32_t be_spark_rmsnorm_f32(
    const float *x, size_t x_len, const float *weight, size_t weight_len,
    float eps, float *out, size_t out_len, be_kernel_probe_t *out_probe)
{
    (void)x; (void)x_len; (void)weight; (void)weight_len; (void)eps; (void)out; (void)out_len;
    return set_unavail(out_probe);
}

int32_t be_spark_verify_op(uint32_t op_kind, be_kernel_probe_t *out_probe) {
    (void)op_kind; return set_unavail(out_probe);
}

int32_t be_spark_verify_quant(uint32_t quant_kind, uint32_t rows, uint32_t cols, be_kernel_probe_t *out_probe) {
    (void)quant_kind; (void)rows; (void)cols; return set_unavail(out_probe);
}

int32_t be_spark_verify_dio_arena(
    const uint8_t *path, size_t path_len, uint64_t expected_fnv1a, be_kernel_probe_t *out_probe)
{
    (void)path; (void)path_len; (void)expected_fnv1a; return set_unavail(out_probe);
}

int32_t be_spark_bench_roofline(uint32_t bench_kind, be_kernel_probe_t *out_probe) {
    (void)bench_kind; return set_unavail(out_probe);
}

int32_t be_spark_roce_selftest(
    uint32_t rank,
    uint32_t world_size,
    const uint8_t *peer_host, size_t peer_host_len,
    uint32_t port,
    be_spark_roce_stats_t *out_stats)
{
    (void)rank; (void)world_size; (void)peer_host; (void)peer_host_len; (void)port;
    if (out_stats) {
        memset(out_stats, 0, sizeof(*out_stats));
        out_stats->status = BE_ERR_UNAVAILABLE;
    }
    return BE_ERR_UNAVAILABLE;
}

int32_t be_spark_run_infer_cluster(
    const uint8_t *model_path, size_t model_path_len,
    const int32_t *prompt_ids, size_t prompt_len,
    uint32_t max_new_tokens,
    uint32_t kv_mode,
    uint32_t weight_mode,
    uint32_t tp_rank,
    uint32_t tp_world_size,
    const uint8_t *peer_host, size_t peer_host_len,
    uint32_t roce_port,
    uint32_t enable_spec,
    int32_t *out_tokens, size_t out_cap,
    be_spark_infer_stats_t *out_stats)
{
    (void)model_path; (void)model_path_len; (void)prompt_ids; (void)prompt_len;
    (void)max_new_tokens; (void)kv_mode; (void)weight_mode;
    (void)tp_rank; (void)tp_world_size; (void)peer_host; (void)peer_host_len;
    (void)roce_port; (void)enable_spec; (void)out_tokens; (void)out_cap;
    if (out_stats) {
        memset(out_stats, 0, sizeof(*out_stats));
        out_stats->status = BE_ERR_UNAVAILABLE;
    }
    return BE_ERR_UNAVAILABLE;
}

int32_t be_spark_run_infer(
    const uint8_t *model_path, size_t model_path_len,
    const int32_t *prompt_ids, size_t prompt_len,
    uint32_t max_new_tokens,
    uint32_t kv_mode,
    uint32_t weight_mode,
    int32_t *out_tokens, size_t out_cap,
    be_spark_infer_stats_t *out_stats)
{
    (void)model_path; (void)model_path_len; (void)prompt_ids; (void)prompt_len;
    (void)max_new_tokens; (void)kv_mode; (void)weight_mode; (void)out_tokens; (void)out_cap;
    if (out_stats) {
        memset(out_stats, 0, sizeof(*out_stats));
        out_stats->status = BE_ERR_UNAVAILABLE;
    }
    return BE_ERR_UNAVAILABLE;
}

#endif

/*
 * blackwell_bridge.c — Runtime-loaded per-device CUDA Driver bridge for homogeneous AND
 * heterogeneous Blackwell nodes (e.g. hosts combining B300/GB300 sm_103a HBM3e GPUs and
 * discrete RTX PRO 6000 sm_120a GDDR7 GPUs).
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#include <stdio.h>
#include <string.h>
#include "blackwell_bridge.h"

#if defined(__linux__)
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
typedef CUresult (*fn_cuDeviceCanAccessPeer)(int *, CUdevice, CUdevice);

#define BE_CU_ATTR_MULTIPROCESSOR_COUNT  16
#define BE_CU_ATTR_CLOCK_RATE            13
#define BE_CU_ATTR_INTEGRATED            18
#define BE_CU_ATTR_COMPUTE_MAJOR         75
#define BE_CU_ATTR_COMPUTE_MINOR         76
#define BE_CU_ATTR_PAGEABLE_ACCESS       88

typedef int32_t (*fn_be_cuda_rmsnorm)(
    const float *, size_t, const float *, size_t, float, float *, size_t, be_kernel_probe_t *);

static uint64_t linux_host_ram_bytes(void) {
    long pages = sysconf(_SC_PHYS_PAGES);
    long psize = sysconf(_SC_PAGE_SIZE);
    if (pages <= 0 || psize <= 0) return 0;
    return (uint64_t)pages * (uint64_t)psize;
}

int32_t be_blackwell_probe_index(uint32_t device_index, be_device_info_t *out_info) {
    if (!out_info) return BE_ERR_INVALID_ARG;
    memset(out_info, 0, sizeof(*out_info));
    out_info->abi_version = BLOODENGINE_ABI_VERSION;
    out_info->backend_kind = BE_BACKEND_CUDA_BLACKWELL;

    void *lib = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!lib) return BE_ERR_UNAVAILABLE;

    fn_cuInit p_init = (fn_cuInit)dlsym(lib, "cuInit");
    fn_cuDeviceGetCount p_count = (fn_cuDeviceGetCount)dlsym(lib, "cuDeviceGetCount");
    fn_cuDeviceGet p_get = (fn_cuDeviceGet)dlsym(lib, "cuDeviceGet");
    fn_cuDeviceGetName p_name = (fn_cuDeviceGetName)dlsym(lib, "cuDeviceGetName");
    fn_cuDeviceTotalMem_v2 p_mem = (fn_cuDeviceTotalMem_v2)dlsym(lib, "cuDeviceTotalMem_v2");
    fn_cuDeviceGetAttribute p_attr = (fn_cuDeviceGetAttribute)dlsym(lib, "cuDeviceGetAttribute");
    fn_cuDeviceCanAccessPeer p_peer = (fn_cuDeviceCanAccessPeer)dlsym(lib, "cuDeviceCanAccessPeer");

    if (!p_init || !p_count || !p_get || !p_name || !p_mem || !p_attr) {
        dlclose(lib);
        return BE_ERR_UNAVAILABLE;
    }
    if (p_init(0) != 0) { dlclose(lib); return BE_ERR_UNAVAILABLE; }
    int count = 0;
    if (p_count(&count) != 0 || count <= 0 || device_index >= (uint32_t)count) {
        dlclose(lib);
        return BE_ERR_UNAVAILABLE;
    }

    CUdevice dev = 0;
    if (p_get(&dev, (int)device_index) != 0) { dlclose(lib); return BE_ERR_UNAVAILABLE; }

    int major = 0, minor = 0, sms = 0, integrated = 0, clk_khz = 0, coherent = 0;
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
    p_attr(&coherent, BE_CU_ATTR_PAGEABLE_ACCESS, dev);

    int has_p2p = 0;
    if (count >= 2 && p_peer) {
        int other_idx = (device_index == 0u) ? 1 : 0;
        CUdevice peer = 0;
        if (p_get(&peer, other_idx) == 0) p_peer(&has_p2p, dev, peer);
    }
    dlclose(lib);

    /* Datacenter Blackwell (sm_100/sm_103: B200/B300/GB300) or Discrete Workstation Blackwell (sm_120: RTX PRO 6000) */
    int is_dc_blackwell = (major == 10);
    int is_ws_blackwell = (major == 12 && minor == 0);
    int supported = is_dc_blackwell || is_ws_blackwell;

    out_info->available = supported ? 1u : 0u;
    out_info->device_count = (uint32_t)count;
    out_info->compute_major = (uint32_t)major;
    out_info->compute_minor = (uint32_t)minor;
    out_info->sm_or_core_count = (uint32_t)sms;
    /* Discrete RTX PRO 6000 (sm_120) is strictly non-unified GDDR7; only GB300 C2C or integrated is coherent */
    out_info->unified_memory = (is_dc_blackwell && (integrated || coherent)) ? 1u : 0u;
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

    uint64_t feats = BE_FEAT_CUDA_GRAPHS | BE_FEAT_BLACKWELL_FP4 | BE_FEAT_BLACKWELL_MXFP8 | BE_FEAT_HOST_MAPPED_OVF;
    if (is_dc_blackwell) {
        feats |= BE_FEAT_TCGEN05_TMEM;
        if (count > 1) feats |= BE_FEAT_NVLINK_P2P;
        if (coherent) feats |= BE_FEAT_NVLINK_C2C | BE_FEAT_UNIFIED_MEMORY;
    } else if (is_ws_blackwell) {
        if (has_p2p) feats |= BE_FEAT_PCIE_P2P;
    }
    out_info->feature_flags = feats;
    return supported ? BE_OK : BE_ERR_UNAVAILABLE;
}

int32_t be_blackwell_probe(be_device_info_t *out_info) {
    return be_blackwell_probe_index(0u, out_info);
}

int32_t be_blackwell_rmsnorm_f32(
    const float *x, size_t x_len, const float *weight, size_t weight_len,
    float eps, float *out, size_t out_len, be_kernel_probe_t *out_probe)
{
    void *lib = dlopen("libbloodengine_cuda_blackwell.so", RTLD_LAZY | RTLD_LOCAL);
    if (!lib) {
        if (out_probe) { memset(out_probe, 0, sizeof(*out_probe)); out_probe->status = BE_ERR_UNAVAILABLE; }
        return BE_ERR_UNAVAILABLE;
    }
    fn_be_cuda_rmsnorm fn = (fn_be_cuda_rmsnorm)dlsym(lib, "be_cuda_blackwell_rmsnorm_f32");
    if (!fn) { dlclose(lib); return BE_ERR_UNAVAILABLE; }
    int32_t rc = fn(x, x_len, weight, weight_len, eps, out, out_len, out_probe);
    dlclose(lib);
    return rc;
}

#else

int32_t be_blackwell_probe_index(uint32_t device_index, be_device_info_t *out_info) {
    (void)device_index;
    if (!out_info) return BE_ERR_INVALID_ARG;
    memset(out_info, 0, sizeof(*out_info));
    out_info->abi_version = BLOODENGINE_ABI_VERSION;
    out_info->backend_kind = BE_BACKEND_CUDA_BLACKWELL;
    out_info->available = 0;
    return BE_ERR_UNAVAILABLE;
}

int32_t be_blackwell_probe(be_device_info_t *out_info) {
    return be_blackwell_probe_index(0u, out_info);
}

int32_t be_blackwell_rmsnorm_f32(
    const float *x, size_t x_len, const float *weight, size_t weight_len,
    float eps, float *out, size_t out_len, be_kernel_probe_t *out_probe)
{
    (void)x; (void)x_len; (void)weight; (void)weight_len; (void)eps; (void)out; (void)out_len;
    if (out_probe) { memset(out_probe, 0, sizeof(*out_probe)); out_probe->status = BE_ERR_UNAVAILABLE; }
    return BE_ERR_UNAVAILABLE;
}

#endif

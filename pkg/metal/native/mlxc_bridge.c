/*
 * mlxc_bridge.c — Optional runtime-loaded upstream `ml-explore/mlx-c` (MIT License) C bridge.
 *
 * Searches BLOODENGINE_MLXC_LIB and standard shared library locations via dlopen so BloodEngine
 * can interoperate with upstream MLX C (`libmlxc.dylib` / `libmlxc.so`) when installed while
 * remaining 100% standalone when absent.
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>
#include "metal_bridge.h"

#if defined(__APPLE__) || defined(__linux__)
#include <dlfcn.h>

typedef struct mlx_string_ { void *ctx; } mlx_string;
typedef int (*fn_mlx_version)(mlx_string *);
typedef const char *(*fn_mlx_string_data)(mlx_string);
typedef void (*fn_mlx_string_free)(mlx_string);
typedef int (*fn_mlx_metal_is_available)(bool *);
typedef int (*fn_mlx_get_active_memory)(size_t *);
typedef int (*fn_mlx_get_cache_memory)(size_t *);
typedef int (*fn_mlx_set_cache_limit)(size_t *, size_t);
typedef int (*fn_mlx_set_wired_limit)(size_t *, size_t);

static void *g_mlxc_lib = NULL;

static void *be_open_mlxc(void) {
    if (g_mlxc_lib) return g_mlxc_lib;
    const char *env_path = getenv("BLOODENGINE_MLXC_LIB");
    if (env_path && env_path[0] != '\0') {
        void *h = dlopen(env_path, RTLD_LAZY | RTLD_LOCAL);
        if (h) { g_mlxc_lib = h; return h; }
    }
#if defined(__APPLE__)
    static const char *kCandidates[] = {
        "libmlxc.dylib",
        "/opt/homebrew/lib/libmlxc.dylib",
        "/usr/local/lib/libmlxc.dylib",
    };
#else
    static const char *kCandidates[] = {
        "libmlxc.so",
        "/usr/local/lib/libmlxc.so",
        "/usr/lib/libmlxc.so",
    };
#endif
    for (size_t i = 0; i < sizeof(kCandidates) / sizeof(kCandidates[0]); i++) {
        void *h = dlopen(kCandidates[i], RTLD_LAZY | RTLD_LOCAL);
        if (h) { g_mlxc_lib = h; return h; }
    }
    return NULL;
}

int32_t be_mlxc_probe(be_mlxc_info_t *out_info) {
    if (!out_info) return BE_ERR_INVALID_ARG;
    memset(out_info, 0, sizeof(*out_info));

    void *lib = be_open_mlxc();
    if (!lib) return BE_ERR_UNAVAILABLE;

    out_info->available = 1;

    fn_mlx_version p_ver = (fn_mlx_version)dlsym(lib, "mlx_version");
    fn_mlx_string_data p_sdata = (fn_mlx_string_data)dlsym(lib, "mlx_string_data");
    fn_mlx_string_free p_sfree = (fn_mlx_string_free)dlsym(lib, "mlx_string_free");
    if (p_ver && p_sdata && p_sfree) {
        mlx_string ver = { NULL };
        if (p_ver(&ver) == 0 && ver.ctx != NULL) {
            const char *s = p_sdata(ver);
            if (s) {
                size_t len = strlen(s);
                if (len > sizeof(out_info->version) - 1) len = sizeof(out_info->version) - 1;
                memcpy(out_info->version, s, len);
                out_info->version_len = (uint32_t)len;
            }
            p_sfree(ver);
        }
    }

    fn_mlx_metal_is_available p_metal = (fn_mlx_metal_is_available)dlsym(lib, "mlx_metal_is_available");
    if (p_metal) {
        bool avail = false;
        if (p_metal(&avail) == 0 && avail) {
            out_info->metal_available = 1;
        }
    }

    fn_mlx_get_active_memory p_act = (fn_mlx_get_active_memory)dlsym(lib, "mlx_get_active_memory");
    fn_mlx_get_cache_memory p_cache = (fn_mlx_get_cache_memory)dlsym(lib, "mlx_get_cache_memory");
    size_t act = 0, cache = 0;
    if (p_act && p_act(&act) == 0) out_info->active_bytes = (uint64_t)act;
    if (p_cache && p_cache(&cache) == 0) out_info->cache_bytes = (uint64_t)cache;

    /* Keep libmlxc handle resident: dlclose on ObjC/Metal dylibs on macOS is unsafe. */
    return BE_OK;
}

int32_t be_mlxc_set_limits(uint64_t cache_limit_bytes, uint64_t wired_limit_bytes) {
    void *lib = be_open_mlxc();
    if (!lib) return BE_ERR_UNAVAILABLE;

    fn_mlx_set_cache_limit p_cl = (fn_mlx_set_cache_limit)dlsym(lib, "mlx_set_cache_limit");
    fn_mlx_set_wired_limit p_wl = (fn_mlx_set_wired_limit)dlsym(lib, "mlx_set_wired_limit");
    size_t prev = 0;
    if (cache_limit_bytes > 0 && p_cl) {
        (void)p_cl(&prev, (size_t)cache_limit_bytes);
    }
    if (wired_limit_bytes > 0 && p_wl) {
        (void)p_wl(&prev, (size_t)wired_limit_bytes);
    }
    return BE_OK;
}

#else

int32_t be_mlxc_probe(be_mlxc_info_t *out_info) {
    if (!out_info) return BE_ERR_INVALID_ARG;
    memset(out_info, 0, sizeof(*out_info));
    return BE_ERR_UNAVAILABLE;
}

int32_t be_mlxc_set_limits(uint64_t cache_limit_bytes, uint64_t wired_limit_bytes) {
    (void)cache_limit_bytes;
    (void)wired_limit_bytes;
    return BE_ERR_UNAVAILABLE;
}

#endif

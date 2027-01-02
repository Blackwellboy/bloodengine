/* The 2-bit JANGH2 expert kernels for 1 to 16 rows: 6d' (all words of a row at once, x side by side) against 6d.
 * Times both and compares every output bit for bit. Exit 1 on the first shape with other bits.
 * nvcc -std=c++20 -O3 -gencode=arch=compute_121a,code=sm_121a -I native/include -I native/common -I native/cuda \
 *      -I native/cuda/common -I native/cuda/spark native/cuda/tests/test_spark_moe_jh2_row.cu -o /tmp/test_jh2_row
 * test_jh2_row [K I E top_k sets] : the default is Hy4.1's shape on one Spark, about 1 GB. */
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "../spark/spark_moe_3d.cuh"
namespace m3 = bloodengine::spark::moe3d;
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("CUDA %s line %d\n", cudaGetErrorString(e_), __LINE__); std::exit(1); } } while (0)

static __global__ void k_fill(uint32_t* p, size_t n, uint64_t seed) {
    for (size_t i = blockIdx.x * 256ull + threadIdx.x; i < n; i += 256ull * gridDim.x) {
        uint64_t z = (i + seed) * 0x9E3779B97F4A7C15ull;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull; z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        p[i] = static_cast<uint32_t>(z ^ (z >> 31));
    }
}
static uint64_t rs = 12345;
static int g_bad = 0;
static uint32_t rnd() { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return static_cast<uint32_t>(rs >> 16); }

struct Ctx {
    m3::Moe3DProj gate, up, down;
    uint32_t K, I, E, topk, sets, M;
    int32_t* ids; float* w; float* x; float* act_in; float* xl; float* act_l; float* act; float* dn;
    m3::Moe3DUniqueExp* uniq; uint32_t* n_uniq;
};
template <class G, class D>
static void run(Ctx& c, const char* name, G g, D d, std::vector<float>& ra, std::vector<float>& rd, bool ref) {
    cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    const uint32_t mk = c.M * c.topk;
    const size_t na = static_cast<size_t>(mk) * c.I, nd = static_cast<size_t>(c.M == 1 ? 1 : mk) * c.K;
    std::vector<float> ha(na), hd(nd); std::vector<double> tg, td; size_t bad = 0;
    if (ref) { ra.assign(na * c.sets, 0.f); rd.assign(nd * c.sets, 0.f); }
    for (int rep = 0; rep < 4; ++rep) {
        double sg = 0, sd = 0;
        for (uint32_t s = 0; s < c.sets; ++s) {
            const int32_t* ids = c.ids + static_cast<size_t>(s) * mk;
            const m3::Moe3DUniqueExp* uq = nullptr; uint32_t nq = c.topk;
            if (c.M > 1) {
                m3::k_moe3d_dedup_m16<<<1, 256>>>(ids, c.uniq, c.n_uniq, mk, c.E, 0u, c.E);
                uq = c.uniq; CK(cudaMemcpy(&nq, c.n_uniq, 4, cudaMemcpyDeviceToHost));
            }
            if (rep == 0) { CK(cudaMemset(c.act, 0, na * 4)); CK(cudaMemset(c.dn, 0, nd * 4)); }
            const uint32_t y = c.M > 1 ? mk : c.topk;
            CK(cudaDeviceSynchronize());
            CK(cudaEventRecord(a)); g(c, dim3((c.I + 3) / 4, y), ids, uq); CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b));
            float ms; CK(cudaEventElapsedTime(&ms, a, b)); sg += ms;
            CK(cudaEventRecord(a)); d(c, dim3((c.K + 3) / 4, c.M > 1 ? mk : 1), ids, uq); CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b));
            CK(cudaEventElapsedTime(&ms, a, b)); sd += ms;
            if (rep == 0) {
                CK(cudaMemcpy(ha.data(), c.act, na * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(hd.data(), c.dn, nd * 4, cudaMemcpyDeviceToHost));
                if (ref) { std::memcpy(&ra[na * s], ha.data(), na * 4); std::memcpy(&rd[nd * s], hd.data(), nd * 4); }
                else bad += (std::memcmp(&ra[na * s], ha.data(), na * 4) != 0) + (std::memcmp(&rd[nd * s], hd.data(), nd * 4) != 0);
            }
        }
        if (rep) { tg.push_back(sg / c.sets); td.push_back(sd / c.sets); }
    }
    std::sort(tg.begin(), tg.end()); std::sort(td.begin(), td.end());
    std::printf("M=%u %-18s gate+up %7.4f ms  down %7.4f ms  both %7.4f  x41 %6.2f ms  %s\n", c.M, name, tg[1], td[1], tg[1] + td[1],
                41 * (tg[1] + td[1]), ref ? "reference" : (bad ? "DIFFERENT BITS" : "same bits"));
    if (!ref && bad) g_bad = 1;
    std::fflush(stdout);
}
template <int NG, int ND>
static void variant(Ctx& c, const char* name, std::vector<float>& ra, std::vector<float>& rd) {
    run(c, name,
        [](Ctx& c, dim3 g, const int32_t* ids, const m3::Moe3DUniqueExp* uq) {
            m3::k_moe3d_gu_coop_jh2_row<float, NG><<<g, 128>>>(c.gate, c.up, uq, uq ? c.n_uniq : nullptr, ids, c.xl, c.xl, c.act, c.topk, (uint32_t)m3::ACT_PRESILU_CLAMP10, 10.0f, 0u, c.E); CK(cudaGetLastError()); },
        [](Ctx& c, dim3 g, const int32_t* ids, const m3::Moe3DUniqueExp* uq) {
            m3::k_moe3d_down_coop_jh2_row<ND><<<g, 128>>>(c.down, uq, uq ? c.n_uniq : nullptr, ids, c.w, c.act_l, c.dn, c.topk, 0u, c.E); CK(cudaGetLastError()); },
        ra, rd, false);
}
int main(int argc, char** argv) {
    Ctx c{}; auto A = [&](int i, uint32_t d) { return argc > i ? static_cast<uint32_t>(std::atoi(argv[i])) : d; };
    c.K = A(1, 1536); c.I = A(2, 1536); c.E = A(3, 512); c.topk = A(4, 16); c.sets = A(5, 24);
    const size_t gw = static_cast<size_t>(c.E) * 2 * c.I * (c.K / 16), dw = static_cast<size_t>(c.E) * c.K * (c.I / 16);
    uint32_t *wg, *wd; __half *sg, *sd;
    CK(cudaMalloc(&wg, gw * 4)); CK(cudaMalloc(&wd, dw * 4));
    k_fill<<<2048, 256>>>(wg, gw, 1); k_fill<<<2048, 256>>>(wd, dw, 77);
    const size_t ng = static_cast<size_t>(c.E) * 2 * c.I, nd = static_cast<size_t>(c.E) * c.K;
    auto halfs = [&](size_t n, __half** out) { std::vector<__half> h(n); for (auto& v : h) v = __float2half(0.01f + 0.01f * (rnd() % 1000) / 1000.f); CK(cudaMalloc(out, n * 2)); CK(cudaMemcpy(*out, h.data(), n * 2, cudaMemcpyHostToDevice)); };
    halfs(ng, &sg); halfs(nd, &sd);
    auto proj = [&](uint32_t N, uint32_t K, const void* w, const void* s, uint32_t off, uint32_t sn) { m3::Moe3DProj p{}; p.kind = m3::MOE3D_JANGH2; p.E = c.E; p.N = N; p.K = K; p.bits = 2; p.wpr = K / 16; p.d_w = w; p.d_s = s; p.row_offset = off; p.stride_n = sn; return p; };
    c.gate = proj(c.I, c.K, wg, sg, 0, 2 * c.I); c.up = proj(c.I, c.K, wg, sg, c.I, 2 * c.I); c.down = proj(c.K, c.I, wd, sd, 0, 0);
    const uint32_t mm = 8 * c.topk;
    auto side = [&](float* raw, size_t rows, uint32_t K, float** plain, float** out) {
        CK(cudaMalloc(plain, rows * K * 4)); CK(cudaMalloc(out, rows * K * 4));
        m3::k_moe3d_fwht32_batch<<<dim3((K / 32 + 3) / 4, rows), 128>>>(raw, *plain, rows, K); CK(cudaGetLastError());
        m3::k_moe3d_fwht32_side<<<dim3((K / 32 + 3) / 4, rows), 128>>>(raw, *out, rows, K); CK(cudaGetLastError());
    };
    auto floats = [&](size_t n, uint32_t K, float** out, float** out2) { std::vector<float> h(n); for (auto& v : h) v = ((rnd() % 20001) - 10000.f) / 5000.f; CK(cudaMalloc(out, n * 4)); CK(cudaMemcpy(*out, h.data(), n * 4, cudaMemcpyHostToDevice)); if (out2) { float* raw = *out; side(raw, n / K, K, out, out2); } };
    floats(static_cast<size_t>(16) * c.K, c.K, &c.x, &c.xl); floats(static_cast<size_t>(mm) * c.I, c.I, &c.act_in, &c.act_l); floats(mm, 1, &c.w, nullptr);
    CK(cudaMalloc(&c.act, static_cast<size_t>(mm) * c.I * 4)); CK(cudaMalloc(&c.dn, static_cast<size_t>(mm) * c.K * 4));
    CK(cudaMalloc(&c.uniq, mm * sizeof(m3::Moe3DUniqueExp))); CK(cudaMalloc(&c.n_uniq, 4));
    std::printf("K=%u I=%u E=%u top_k=%u, %u expert sets, %.1f MB a row and layer\n", c.K, c.I, c.E, c.topk, c.sets, c.topk * 3.0 * c.K * c.I / 4 / 1e6);
    for (uint32_t M : {1u, 2u, 4u, 6u, 8u}) {
        c.M = M; const uint32_t mk = M * c.topk; std::vector<int32_t> ids(static_cast<size_t>(mk) * c.sets);
        for (uint32_t s = 0; s < c.sets; ++s) {
            std::vector<int32_t> first(c.topk);
            for (uint32_t m = 0; m < M; ++m) { /* a quarter of a row's experts are those of row 0, as in text */
                std::vector<char> used(c.E, 0);
                for (uint32_t k = 0; k < c.topk; ++k) {
                    int32_t e; if (m && k % 4 == 0) e = first[k]; else do e = static_cast<int32_t>(rnd() % c.E); while (used[e] || (m && std::find(first.begin(), first.end(), e) != first.end()));
                    used[e] = 1; ids[(static_cast<size_t>(s) * M + m) * c.topk + k] = e; if (!m) first[k] = e;
                }
            }
        }
        CK(cudaMalloc(&c.ids, ids.size() * 4)); CK(cudaMemcpy(c.ids, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice));
        std::vector<float> ra, rd;
        run(c, "now (6d)",
            [](Ctx& c, dim3 g, const int32_t* ids, const m3::Moe3DUniqueExp* uq) { m3::k_moe3d_gu_coop_jangh2<float><<<g, 128>>>(c.gate, c.up, uq, uq ? c.n_uniq : nullptr, ids, c.x, c.x, c.act, c.topk, (uint32_t)m3::ACT_PRESILU_CLAMP10, 10.0f, 0u, c.E); CK(cudaGetLastError()); },
            [](Ctx& c, dim3 g, const int32_t* ids, const m3::Moe3DUniqueExp* uq) { m3::k_moe3d_down_coop_jangh2<<<g, 128>>>(c.down, uq, uq ? c.n_uniq : nullptr, ids, c.w, c.act_in, c.dn, c.topk, 0u, c.E); CK(cudaGetLastError()); },
            ra, rd, true);
        const uint32_t pg = (c.K / 16 + 31) / 32, pd = (c.I / 16 + 31) / 32;
        if (pg == 3 && pd == 3)      variant<3, 3>(c, "row at once (6d')", ra, rd);
        else if (pg == 3 && pd == 2) variant<3, 2>(c, "row at once (6d')", ra, rd);
        else if (pg == 3 && pd == 1) variant<3, 1>(c, "row at once (6d')", ra, rd);
        else if (pg == 4 && pd == 1) variant<4, 1>(c, "row at once (6d')", ra, rd);
        else std::printf("no variant for this shape\n");
        CK(cudaFree(c.ids));
    }
    return g_bad;
}

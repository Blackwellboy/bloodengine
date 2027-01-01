"""Run python3 spark_diffusion_sizes.py to check image sizes and the VAE attention launches (needs only g++)."""
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

SOURCE = (Path(__file__).resolve().parents[1] / "spark/spark_diffusion.cu").read_text()


def function(name):
    start = SOURCE.index(f"static {name}(")
    return SOURCE[start:SOURCE.index("\n}\n", start) + 3]


# Stand-in for the launch: refuse what CUDA refuses, else run every block's query row on small inputs.
MAIN = r"""
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>
struct dim3 { uint32_t x, y; dim3(uint32_t a, uint32_t b) : x(a), y(b) {} };
static uint32_t base_c, launches;
static std::vector<uint32_t> written;
static const float *q0, *k0, *v0;
static float* o0;
static void launch(dim3 grid, const float* q, const float* k, const float* v, const float* bias, float* o,
                   uint32_t Sq, uint32_t Sk, uint32_t valid, uint32_t qh, uint32_t kvh, uint32_t hd, float scale, uint32_t causal) {
    ++launches;
    if (grid.x > 65535u || grid.y > 65535u) return;
    assert(k == k0 && v == v0 && !bias && qh == 1 && kvh == 1 && hd == base_c && !causal);
    assert(Sk == written.size() && valid == Sk && scale == 1.0f / std::sqrt(float(hd)));
    assert(q - q0 == o - o0 && (q - q0) % hd == 0);
    for (uint32_t b = 0; b < grid.y && b < Sq; ++b) ++written.at((q - q0) / hd + b);
}
@CODE@
int main() {
    base_c = 2;
    for (uint32_t S : {1u, 256u, 65535u, 65536u, 131070u, 131071u, 200000u}) {
        std::vector<float> q(size_t(S) * 2), k(2), v(2), o(size_t(S) * 2);
        q0 = q.data(), k0 = k.data(), v0 = v.data(), o0 = o.data();
        written.assign(S, 0);
        launches = 0;
        run_vae_sdpa(q0, k0, v0, o0, S, 2);
        for (uint32_t n : written) assert(n == 1);
        assert(launches == (S + 65534) / 65535);
    }
    auto fit = [](uint32_t h, uint32_t w, uint32_t eh, uint32_t ew) { return fit_image_size(h, w) && h == eh && w == ew; };
    assert(fit(1024, 1024, 1024, 1024) && fit(16, 2048, 16, 2048));
    assert(fit(1080, 1920, 1072, 1920) && fit(1032, 1039, 1024, 1024));
    uint32_t h = 15, w = 512;
    assert(!fit_image_size(h, w));
    // The reference image has the size that was asked for: keep its top left part, never use another picture.
    h = 33, w = 50;
    std::vector<float> ref(33 * 50 * 3), rgb;
    for (size_t i = 0; i < ref.size(); ++i) ref[i] = float(i);
    auto save = [&](size_t n) { FILE* f = fopen("ref.raw", "wb"); fwrite(ref.data(), 4, n, f); fclose(f); };
    save(ref.size());
    assert(fit_image_size(h, w) && h == 32 && w == 48 && read_ref_image("ref.raw", 33, 50, h, w, rgb) && rgb.size() == 32 * 48 * 3);
    for (uint32_t y = 0; y < h; ++y)
        for (uint32_t x = 0; x < w * 3; ++x) assert(rgb[y * w * 3 + x] == float(y * 150 + x));
    assert(!read_ref_image("ref.raw", h, w, h, w, rgb) && !read_ref_image("missing.raw", 33, 50, h, w, rgb));
    save(ref.size() - 1);
    assert(!read_ref_image("ref.raw", 33, 50, h, w, rgb));
}
"""
code = function("void run_vae_sdpa") + function("bool fit_image_size") + function("bool read_ref_image")
code, launches = re.subn(r"k_sdpa_general<<<(dim3\([^)]*\)), 32u>>>\(", r"launch(\1, ", code)
assert launches == 1
# Both VAE middle blocks go through the helper, and both pipelines check their size.
assert len(re.findall(r"\brun_vae_sdpa\(d_q, d_k, d_v, ", SOURCE)) == 2
assert SOURCE.count("if (!fit_image_size(height, width)) return 2;") == 2
with TemporaryDirectory() as directory:
    tmp = Path(directory)
    (tmp / "main.cpp").write_text(MAIN.replace("@CODE@", code))
    subprocess.run(["g++", "-std=c++17", "-fsanitize=address,undefined", tmp / "main.cpp", "-o", tmp / "main"], check=True)
    subprocess.run([tmp / "main"], cwd=tmp, check=True)
print("image sizes and VAE attention: ok")

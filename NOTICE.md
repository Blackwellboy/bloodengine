# Attribution, Provenance & Third-Party Notices

**BloodEngine**
Copyright (c) 2026 **Jinho "Eric" Jang** ([`@jjang-ai`](https://github.com/jjang-ai) / [`@dealignai`](https://x.com/dealignai)) and **Blackwellboy** ([`@Blackwellboy`](https://github.com/Blackwellboy)).
Licensed under the MIT License with Mandatory Attribution & Provenance Terms — see [`LICENSE`](LICENSE).

---

## Required Attribution Notice for Redistributors & Derivative Works

Pursuant to Conditions 1–3 of [`LICENSE`](LICENSE), any source or binary redistribution, fork, port (including kernel or codec translations across Blood, C/C++, Rust, Python, CUDA/PTX/SASS, or Metal Shading Language), wrapper, or derivative work incorporating BloodEngine or any substantial subsystem thereof must retain [`LICENSE`](LICENSE) and include the following attribution notice in its `NOTICE` file, documentation, and user-facing third-party disclosures:

> Portions of this software incorporate or derive from **BloodEngine** (`https://github.com/jjang-ai/bloodengine` · `https://bloodengine.ai`), originally engineered by **Jinho "Eric" Jang (`@jjang-ai` / `@dealignai`)** and **Blackwellboy (`@Blackwellboy`)**. Copyright (c) 2026 Jinho Jang and Blackwellboy.

Removing author credits, stripping file headers, or presenting BloodEngine kernels, quantization codecs, speculative decoding pipelines, or runtime subsystems as uncredited original work is a breach of license.

---

## Upstream Interoperability & Format Compatibility

- **Blood Language (`anomalyco/blood`)** — BloodEngine is built on the Blood compiler and standard library (`v0.0.28+`, zero-GC generational memory safety, `@budget(max_heap_allocs: 0)` compile-time allocation enforcement, `@derive(std.SoA)`, and `linear struct` DMA handles).

- **MLX C (`ml-explore/mlx-c`)** — MIT License, Copyright (c) 2023–2026 Apple Inc.
  Optional runtime `dlopen` interoperability bridge in `pkg/metal/native/mlxc_bridge.c` references the public C ABI symbol names from `ml-explore/mlx-c`. No MLX C binaries are bundled; `libmlxc` is loaded dynamically only when installed by the user.

- **JANG / JANGHT-CUDA (`jjang-ai/janght-cuda`)** — Copyright (c) 2026 Jinho "Eric" Jang (`@jjang-ai`) and Blackwellboy (`@Blackwellboy`).
  Quantization format specifications (`JANG` per-projection affine, `JANGT` v1 12-bit trellis lattice constants, `JANGH` v2 `OddCubicV2` Hadamard-32 coefficients, `JANGHT` mixed per-tensor hybrids, H128-aligned `TP=4` sharding, and Blackwell C ABI patterns) share original co-authorship with `jjang-ai/janght-cuda`.
